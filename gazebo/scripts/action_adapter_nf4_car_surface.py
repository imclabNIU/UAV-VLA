
import os
import json
import math
import time
import argparse
import subprocess
import re


# ============================================================
# Fixed shared-data paths
# ============================================================

ACTION_FILE = "/workspace/data/live/action.txt"
TERMINATION_FILE = "/workspace/data/live/termination.json"
ACTION_ACK_FILE = "/workspace/data/live/action_ack.json"


# ============================================================
# Startup helpers
# ============================================================

def remove_old_file(path):

    if os.path.exists(path):
        os.remove(path)
        print(f"[INIT] Removed old file: {path}")


def reset_action_file(action_file):

    remove_old_file(action_file)


# ============================================================
# Command-line arguments
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="VLA -> Gazebo Action Adapter"
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to task configuration JSON file",
    )

    return parser.parse_args()


# ============================================================
# Load configuration
# ============================================================

def load_config(config_path):

    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}"
        )

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)


# ============================================================
# Task completion checker
# ============================================================

def check_task_completion(pose, step, config):

    # FIX 16: approximate horizontal car-body surface distance.
    term = config.get("termination", {})

    if term.get("type") == "car_surface_2d":

        target = term["target_position"]

        cx = float(target["x"])
        cy = float(target["y"])

        length = float(term["car_length_m"])
        width = float(term["car_width_m"])
        yaw = float(term["car_yaw_rad"])
        radius = float(term["success_radius"])

        if length <= 0 or width <= 0 or radius < 0:
            raise ValueError("Invalid car surface geometry")

        dx = float(pose["x"]) - cx
        dy = float(pose["y"]) - cy

        # World coordinates -> vehicle-local coordinates
        lx = math.cos(yaw) * dx + math.sin(yaw) * dy
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy

        outside_x = max(abs(lx) - length / 2.0, 0.0)
        outside_y = max(abs(ly) - width / 2.0, 0.0)

        surface_distance = math.hypot(outside_x, outside_y)

        print(
            f"[CAR SURFACE] Distance={surface_distance:.3f} m "
            f"| Threshold={radius:.3f} m",
            flush=True
        )

        if surface_distance <= radius:
            print(
                "[CAR SURFACE] Within target range -> SUCCESS",
                flush=True
            )
            return "success"

        max_steps = term.get("max_steps")

        if max_steps is not None and step >= int(max_steps):
            return "max_steps_reached"

        return None


    termination = config.get("termination", {})

    if not termination:
        return None

    task_type = termination.get(
        "type",
        "distance"
    )

    target = termination.get("target_position")

    if target is not None:

        dx = float(target["x"]) - pose["x"]
        dy = float(target["y"]) - pose["y"]

        # ----------------------------------------------------
        # Distance completion
        # ----------------------------------------------------

        if task_type == "distance":

            radius = float(
                termination["success_radius"]
            )

            distance = math.hypot(dx, dy)

            if distance <= radius:
                return "success"

        # ----------------------------------------------------
        # Orientation completion
        # ----------------------------------------------------

        elif task_type == "orientation":

            desired_yaw = math.atan2(dy, dx)

            error = math.atan2(
                math.sin(desired_yaw - pose["yaw"]),
                math.cos(desired_yaw - pose["yaw"]),
            )

            tolerance = math.radians(
                float(
                    termination["angle_tolerance_deg"]
                )
            )

            if abs(error) <= tolerance:
                return "success"

        else:

            raise ValueError(
                f"Unsupported termination type: {task_type}"
            )

    # --------------------------------------------------------
    # Maximum steps
    # --------------------------------------------------------

    max_steps = termination.get("max_steps")

    if (
        max_steps is not None
        and step >= int(max_steps)
    ):
        return "max_steps_reached"

    return None


# ============================================================
# Read VLA action
# Format: step forward down yaw
# ============================================================

def read_action(action_file):

    if not os.path.isfile(action_file):
        return None

    try:

        with open(
            action_file,
            "r",
            encoding="utf-8"
        ) as f:
            line = f.readline().strip()

        if not line:
            return None

        parts = line.split()

        if len(parts) != 4:

            print(
                f"[WARNING] Invalid action format: {line}"
            )

            return None

        step = int(parts[0])
        forward = float(parts[1])
        down = float(parts[2])
        yaw_action = float(parts[3])

        if step < 1 or not all(
            math.isfinite(v)
            for v in (forward, down, yaw_action)
        ):

            print(
                f"[WARNING] Invalid action values: {line}"
            )

            return None

        return (
            step,
            forward,
            down,
            yaw_action,
        )

    except (OSError, ValueError) as e:

        print(
            f"[WARNING] Failed to read action: {e}"
        )

        return None


# ============================================================
# Calculate next UAV pose
# ============================================================

def update_pose(
    pose,
    forward,
    down,
    yaw_action,
    control,
):

    x = pose["x"]
    y = pose["y"]
    z = pose["z"]
    yaw = pose["yaw"]

    # --------------------------------------------------------
    # Control parameters
    # --------------------------------------------------------

    forward_scale = float(
        control["forward_scale"]
    )

    vertical_scale = float(
        control["vertical_scale"]
    )

    yaw_scale = float(
        control["yaw_scale"]
    )

    min_altitude = float(
        control["min_altitude"]
    )

    max_altitude = float(
        control["max_altitude"]
    )

    # --------------------------------------------------------
    # Update yaw
    # --------------------------------------------------------

    yaw += yaw_action * yaw_scale

    yaw = math.atan2(
        math.sin(yaw),
        math.cos(yaw),
    )

    # --------------------------------------------------------
    # Forward movement
    # --------------------------------------------------------

    distance = forward * forward_scale

    x += distance * math.cos(yaw)
    y += distance * math.sin(yaw)

    # --------------------------------------------------------
    # Vertical movement
    # --------------------------------------------------------

    z -= down * vertical_scale

    z = max(
        min_altitude,
        min(max_altitude, z)
    )

    return {
        "x": x,
        "y": y,
        "z": z,
        "yaw": yaw,
    }


# ============================================================
# Send pose to Gazebo
# ============================================================


def verify_pose_after_timeout_fix21(model_name, expected_pose):
    """
    Read Gazebo's actual UAV pose after a service timeout.
    Return True only when position and yaw match the target.
    """

    for attempt in range(1, 4):

        try:
            result = subprocess.run(
                ["gz", "model", "-m", model_name, "--pose"],
                capture_output=True,
                text=True,
                timeout=6,
            )

            if result.returncode != 0:
                print(
                    f"[POSE CHECK] Attempt {attempt}: "
                    "state query failed",
                    flush=True
                )
                time.sleep(0.4)
                continue

            match = re.search(
                r"Pose\s*\[\s*XYZ\s*\(m\)\s*\]"
                r"\s*\[\s*RPY\s*\(rad\)\s*\]"
                r"\s*:\s*\[([^\]]+)\]\s*\[([^\]]+)\]",
                result.stdout,
            )

            if match is None:
                print(
                    f"[POSE CHECK] Attempt {attempt}: "
                    "cannot parse UAV pose",
                    flush=True
                )
                time.sleep(0.4)
                continue

            xyz = [float(v) for v in match.group(1).split()]
            rpy = [float(v) for v in match.group(2).split()]

            if len(xyz) != 3 or len(rpy) != 3:
                raise ValueError("Invalid pose dimensions")

            position_error = math.sqrt(
                (xyz[0] - expected_pose["x"]) ** 2
                + (xyz[1] - expected_pose["y"]) ** 2
                + (xyz[2] - expected_pose["z"]) ** 2
            )

            yaw_difference = rpy[2] - expected_pose["yaw"]

            yaw_error = abs(
                math.atan2(
                    math.sin(yaw_difference),
                    math.cos(yaw_difference)
                )
            )

            print(
                f"[POSE CHECK] Attempt {attempt} | "
                f"position_error={position_error:.4f} m | "
                f"yaw_error={yaw_error:.4f} rad",
                flush=True
            )

            if position_error <= 0.03 and yaw_error <= 0.03:
                print(
                    "[POSE VERIFIED] Target pose reached "
                    "despite missing service response",
                    flush=True
                )
                return True

        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            print(
                f"[POSE CHECK] Attempt {attempt}: {e}",
                flush=True
            )

        time.sleep(0.4)

    print(
        "[POSE CHECK FAILED] Target pose not confirmed",
        flush=True
    )
    return False


def send_pose(world_name, model_name, pose):

    x = pose["x"]
    y = pose["y"]
    z = pose["z"]
    yaw = pose["yaw"]

    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)

    request = (
        f'name: "{model_name}", '
        f'position: {{ x: {x}, y: {y}, z: {z} }}, '
        f'orientation: {{ '
        f'x: 0.0, y: 0.0, z: {qz}, w: {qw} '
        f'}}'
    )

    command = [
        "gz", "service",
        "-s", f"/world/{world_name}/set_pose/blocking",
        "--reqtype", "gz.msgs.Pose",
        "--reptype", "gz.msgs.Boolean",
        "--timeout", "20000",
        "--req", request,
    ]

    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=32,
        )

        accepted = (
            result.returncode == 0
            and re.search(
                r"(?im)^\s*data\s*:\s*true\s*$",
                result.stdout
            ) is not None
        )

        if accepted:
            return "service_accepted"

        print(
            "[WARNING] Gazebo did not confirm set_pose; "
            "checking actual UAV pose",
            flush=True
        )
        print(
            f"[SERVICE] {result.stderr.strip()}",
            flush=True
        )

    except (OSError, subprocess.TimeoutExpired) as e:
        print(
            f"[WARNING] set_pose problem: {e}",
            flush=True
        )

    if verify_pose_after_timeout_fix21(model_name, pose):
        return "pose_verified"

    return False



# ============================================================
# Atomic JSON file writer
# ============================================================

def write_json_atomic(path, record):

    directory = os.path.dirname(path)

    if directory:
        os.makedirs(
            directory,
            exist_ok=True
        )

    temp_path = path + ".tmp"

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            record,
            f,
            ensure_ascii=False,
            indent=2
        )

    os.replace(
        temp_path,
        path
    )


# ============================================================
# Write Action ACK
# ============================================================

def write_action_ack(step, pose, config):

    ack_data = {
        "task_name": config["task_name"],
        "world_name": config["world_name"],
        "step": step,
        "status": "applied",
        "ack_level": "gazebo_service_accepted",
        "pose": pose,
        "applied_at": time.time()
    }

    write_json_atomic(
        ACTION_ACK_FILE,
        ack_data
    )

    print(
        f"[ACTION ACK] Step {step}: "
        "Gazebo service accepted pose"
    )


# ============================================================
# Write termination record
# ============================================================

def write_termination(
    step,
    pose,
    config,
    status,
):

    result_data = {
        "task_name": config["task_name"],
        "step": step,
        "status": status,
        "pose": pose,
        "checked_at": time.time()
    }

    write_json_atomic(
        TERMINATION_FILE,
        result_data
    )

    print(
        f"[TERMINATION] {status} at step {step}"
    )

    print(
        f"[TERMINATION] Saved: {TERMINATION_FILE}"
    )


# ============================================================
# Print configuration
# ============================================================

def print_configuration(
    config_path,
    config,
    pose,
):

    control = config["control"]

    print("=" * 70)

    print(
        "VLA model -> Gazebo Action Adapter"
    )

    print("=" * 70)

    print(f"Config       : {config_path}")
    print(
        f"Task         : "
        f"{config.get('task_name', 'unknown')}"
    )
    print(f"World        : {config['world_name']}")
    print(
        f"UAV model    : "
        f"{config['uav']['model_name']}"
    )
    print(f"Action file  : {ACTION_FILE}")
    print(f"ACK file     : {ACTION_ACK_FILE}")
    print(f"Terminate    : {TERMINATION_FILE}")

    print(
        "Initial pose : "
        f"x={pose['x']:.3f}, "
        f"y={pose['y']:.3f}, "
        f"z={pose['z']:.3f}, "
        f"yaw={pose['yaw']:.3f}"
    )

    print(
        "Control      : "
        f"forward={control['forward_scale']}, "
        f"vertical={control['vertical_scale']}, "
        f"yaw={control['yaw_scale']}"
    )

    print(
        "Waiting for VLA model actions..."
    )

    print(
        "Press Ctrl+C to stop."
    )

    if not config.get("termination"):

        print(
            "[WARNING] No termination rules "
            "configured for this task"
        )

    print("=" * 70)


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Arguments and configuration
    # --------------------------------------------------------

    args = parse_arguments()

    config = load_config(
        args.config
    )

    world_name = config["world_name"]

    model_name = config["uav"]["model_name"]

    control = config["control"]

    # --------------------------------------------------------
    # Initial UAV pose
    # --------------------------------------------------------

    initial_pose = config["uav"]["initial_pose"]

    pose = {
        "x": float(initial_pose["x"]),
        "y": float(initial_pose["y"]),
        "z": float(initial_pose["z"]),
        "yaw": float(initial_pose["yaw"]),
    }

    # --------------------------------------------------------
    # Clear previous run records
    # --------------------------------------------------------

    reset_action_file(ACTION_FILE)

    remove_old_file(
        ACTION_ACK_FILE
    )

    remove_old_file(
        TERMINATION_FILE
    )

    # --------------------------------------------------------
    # State
    # --------------------------------------------------------

    last_step = 0

    # --------------------------------------------------------
    # Print startup information
    # --------------------------------------------------------

    print_configuration(
        args.config,
        config,
        pose,
    )

    # --------------------------------------------------------
    # Main control loop
    # --------------------------------------------------------

    try:

        while True:

            action = read_action(
                ACTION_FILE
            )

            if action is None:

                time.sleep(0.05)

                continue

            (
                step,
                forward,
                down,
                yaw_action,
            ) = action

            # ------------------------------------------------
            # Prevent duplicate actions
            # ------------------------------------------------

            if step <= last_step:

                time.sleep(0.05)

                continue

            # ------------------------------------------------
            # Print received action
            # ------------------------------------------------

            print("-" * 70)

            print(
                f"Step {step}"
            )

            print(
                "Action   | "
                f"forward={forward:+.4f} "
                f"down={down:+.4f} "
                f"yaw={yaw_action:+.4f}"
            )

            # ------------------------------------------------
            # Calculate next pose
            # ------------------------------------------------

            next_pose = update_pose(
                pose,
                forward,
                down,
                yaw_action,
                control,
            )

            # ------------------------------------------------
            # Send pose to Gazebo
            # ------------------------------------------------

            pose_sent = send_pose(
                world_name,
                model_name,
                next_pose,
            )

            if not pose_sent:

                print(
                    "[ERROR] set_pose failed; "
                    "adapter stopped."
                )

                break

            # ------------------------------------------------
            # Update state after service success
            # ------------------------------------------------

            pose = next_pose

            last_step = step

            print(
                "Pose     | "
                f"x={pose['x']:+.3f} "
                f"y={pose['y']:+.3f} "
                f"z={pose['z']:+.3f} "
                f"yaw={pose['yaw']:+.3f}"
            )

            print(
                f"Gazebo   | {pose_sent}"
            )

            # ------------------------------------------------
            # Check task completion
            # ------------------------------------------------

            status = check_task_completion(
                pose,
                step,
                config
            )

            # ------------------------------------------------
            # Write termination if task ended
            # ------------------------------------------------

            if status is not None:

                write_termination(
                    step,
                    pose,
                    config,
                    status
                )

            # ------------------------------------------------
            # Write Action ACK for every accepted step
            # ------------------------------------------------

            write_action_ack(
                step,
                pose,
                config
            )

            # ------------------------------------------------
            # Stop after final step
            # ------------------------------------------------

            if status is not None:
                break

            time.sleep(0.05)

    except KeyboardInterrupt:

        print()

        print(
            "Action adapter stopped by user."
        )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()

