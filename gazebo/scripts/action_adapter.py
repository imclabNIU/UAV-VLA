import os
import json
import math
import time
import argparse
import subprocess


# ============================================================
# Fixed shared-data path
# ============================================================

ACTION_FILE = "/workspace/data/live/action.txt"

# ============================================================
# Remove old action file
# ============================================================
def reset_action_file(action_file):
    """
    Remove the action file left by the previous run.

    A new action.txt will be created by live_inference.py
    when VLA model generates the first action.
    """

    if os.path.exists(action_file):
        os.remove(action_file)
        print(f"[INIT] Removed old action file: {action_file}")
    else:
        print(f"[INIT] No existing action file: {action_file}")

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
        help="Path to task configuration JSON file"
    )

    return parser.parse_args()


# ============================================================
# Load configuration
# ============================================================

def load_config(config_path):

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}"
        )

    with open(config_path, "r") as f:
        config = json.load(f)

    return config


# ============================================================
# Read VLA action
#
# action.txt format:
#
# step forward down yaw
#
# Example:
# 12 3.214286 -0.102041 0.067347
# ============================================================

def read_action(action_file):

    if not os.path.exists(action_file):
        return None

    try:

        with open(action_file, "r") as f:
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

        return (
            step,
            forward,
            down,
            yaw_action,
        )

    except Exception as e:

        print(
            f"[WARNING] Failed to read action: {e}"
        )

        return None


# ============================================================
# Pose update
# ============================================================

def update_pose(
    pose,
    forward,
    down,
    yaw_action,
    control,
):

    # --------------------------------------------------------
    # Current pose
    # --------------------------------------------------------

    x = pose["x"]
    y = pose["y"]
    z = pose["z"]
    yaw = pose["yaw"]


    # --------------------------------------------------------
    # Control parameters
    # --------------------------------------------------------

    forward_scale = control["forward_scale"]
    vertical_scale = control["vertical_scale"]
    yaw_scale = control["yaw_scale"]

    min_altitude = control["min_altitude"]
    max_altitude = control["max_altitude"]


    # --------------------------------------------------------
    # Update yaw
    # --------------------------------------------------------

    yaw += yaw_action * yaw_scale

    # Normalize yaw to [-pi, pi]
    yaw = math.atan2(
        math.sin(yaw),
        math.cos(yaw),
    )


    # --------------------------------------------------------
    # Forward movement
    #
    # VLA forward action is interpreted in the UAV's
    # local forward direction.
    #
    # Convert local forward movement into Gazebo world XY.
    # --------------------------------------------------------

    distance = forward * forward_scale

    x += distance * math.cos(yaw)
    y += distance * math.sin(yaw)


    # --------------------------------------------------------
    # Vertical movement
    #
    # VLA model uses "down":
    #
    # positive down -> decrease Gazebo world Z
    # negative down -> increase Gazebo world Z
    # --------------------------------------------------------

    z -= down * vertical_scale


    # --------------------------------------------------------
    # Altitude safety limits
    # --------------------------------------------------------

    z = max(
        min_altitude,
        min(max_altitude, z)
    )


    # --------------------------------------------------------
    # Return updated pose
    # --------------------------------------------------------

    return {
        "x": x,
        "y": y,
        "z": z,
        "yaw": yaw,
    }


# ============================================================
# Send pose to Gazebo
# ============================================================

def send_pose(
    world_name,
    model_name,
    pose,
):

    x = pose["x"]
    y = pose["y"]
    z = pose["z"]
    yaw = pose["yaw"]


    # --------------------------------------------------------
    # Convert yaw -> quaternion
    #
    # roll = 0
    # pitch = 0
    #
    # qz = sin(yaw / 2)
    # qw = cos(yaw / 2)
    # --------------------------------------------------------

    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)


    request = (
        f'name: "{model_name}", '
        f'position: {{ '
        f'x: {x}, '
        f'y: {y}, '
        f'z: {z} '
        f'}}, '
        f'orientation: {{ '
        f'x: 0.0, '
        f'y: 0.0, '
        f'z: {qz}, '
        f'w: {qw} '
        f'}}'
    )


    service_name = (
        f"/world/{world_name}/set_pose"
    )


    command = [
        "gz",
        "service",

        "-s",
        service_name,

        "--reqtype",
        "gz.msgs.Pose",

        "--reptype",
        "gz.msgs.Boolean",

        "--timeout",
        "1000",

        "--req",
        request,
    ]


    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


    if result.returncode != 0:

        print(
            "[ERROR] Gazebo set_pose failed"
        )

        print(
            result.stderr
        )

        return False


    return True


# ============================================================
# Print configuration
# ============================================================

def print_configuration(
    config_path,
    config,
    pose,
):

    world_name = config["world_name"]

    model_name = config["uav"]["model_name"]

    control = config["control"]


    print("=" * 70)

    print(
        "VLA model -> Gazebo Action Adapter"
    )

    print("=" * 70)

    print()

    print(
        f"Config       : {config_path}"
    )

    print(
        f"Task         : {config.get('task_name', 'unknown')}"
    )

    print(
        f"World        : {world_name}"
    )

    print(
        f"UAV model    : {model_name}"
    )

    print(
        f"Action file  : {ACTION_FILE}"
    )

    print()

    print(
        "Initial pose : "
        f"x={pose['x']:.3f}, "
        f"y={pose['y']:.3f}, "
        f"z={pose['z']:.3f}, "
        f"yaw={pose['yaw']:.3f}"
    )

    print()

    print(
        "Control scale:"
    )

    print(
        f"  forward    = {control['forward_scale']}"
    )

    print(
        f"  vertical   = {control['vertical_scale']}"
    )

    print(
        f"  yaw        = {control['yaw_scale']}"
    )

    print()

    print(
        "Altitude:"
    )

    print(
        f"  min        = {control['min_altitude']}"
    )

    print(
        f"  max        = {control['max_altitude']}"
    )

    print()

    print("=" * 70)

    print(
        "Waiting for VLA model actions..."
    )

    print(
        "Press Ctrl+C to stop."
    )

    print("=" * 70)


# ============================================================
# Main
# ============================================================

def main():
    # -----------------------------------------------------------
    # Reset action file
    # -----------------------------------------------------------
    reset_action_file(ACTION_FILE)

    # --------------------------------------------------------
    # Arguments
    # --------------------------------------------------------

    args = parse_arguments()


    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    config = load_config(
        args.config
    )


    world_name = config["world_name"]

    model_name = config["uav"]["model_name"]

    control = config["control"]


    # --------------------------------------------------------
    # Initial UAV pose
    # --------------------------------------------------------

    initial_pose = (
        config["uav"]["initial_pose"]
    )

    pose = {
        "x": float(initial_pose["x"]),
        "y": float(initial_pose["y"]),
        "z": float(initial_pose["z"]),
        "yaw": float(initial_pose["yaw"]),
    }


    # --------------------------------------------------------
    # State
    # --------------------------------------------------------

    last_step = -1


    # --------------------------------------------------------
    # Information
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


            # No action yet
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
            # Prevent executing the same action multiple times
            # ------------------------------------------------

            if step == last_step:

                time.sleep(0.05)

                continue


            last_step = step


            # ------------------------------------------------
            # Print received action
            # ------------------------------------------------

            print()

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
            # Update UAV pose
            # ------------------------------------------------

            pose = update_pose(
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
                pose,
            )


            # ------------------------------------------------
            # Print updated pose
            # ------------------------------------------------

            print(
                "Pose     | "
                f"x={pose['x']:+.3f} "
                f"y={pose['y']:+.3f} "
                f"z={pose['z']:+.3f} "
                f"yaw={pose['yaw']:+.3f}"
            )

            print(
                "Gazebo   | "
                + (
                    "OK"
                    if pose_sent
                    else "FAILED"
                )
            )


            time.sleep(0.05)


    except KeyboardInterrupt:

        print()

        print("=" * 70)

        print(
            "Action adapter stopped."
        )

        print("=" * 70)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":

    main()