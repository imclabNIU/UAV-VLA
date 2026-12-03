
import os
import json
import time
import argparse
import random
import sys
from pathlib import Path
import requests

from datetime import datetime

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from experiment.triggers import should_trigger


# ============================================================
# Default paths
# ============================================================

FRONT_IMAGE = "/workspace/data/live/front.png"
ACTION_FILE = "/workspace/data/live/action.txt"
TERMINATION_FILE = "/workspace/data/live/termination.json"
ACTION_ACK_FILE = "/workspace/data/live/action_ack.json"

PROMPT_DIR = "/workspace/gazebo/prompts"
DATASET_ROOT = "/workspace/data/datasets"

ACK_TIMEOUT = 60.0
FRAME_TIMEOUT = 10.0
POLL_INTERVAL = 0.1

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ============================================================
# Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Gemma 3 -> Gazebo Client"
    )

    parser.add_argument(
        "--config",
        required=True
    )

    parser.add_argument("--dataset-root", default=None, help="Root for newly generated step records")
    return parser.parse_args()


# ============================================================
# Load config and prompt
# ============================================================

def load_config(config_path):

    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_prompt(prompt_file):

    with open(prompt_file, "r", encoding="utf-8") as f:
        prompt = f.read().strip()

    if not prompt:
        raise ValueError(
            f"Prompt file is empty: {prompt_file}"
        )

    return prompt


# ============================================================
# Read JSON safely
# ============================================================

def read_json_if_exists(path):

    if not os.path.isfile(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            result = json.load(f)

        if isinstance(result, dict):
            return result

    except (OSError, ValueError):
        pass

    return None


# ============================================================
# Check task termination
# ============================================================

def task_has_ended():

    if not os.path.isfile(TERMINATION_FILE):
        return False

    result = read_json_if_exists(
        TERMINATION_FILE
    )

    if result is None:
        raise RuntimeError("[TERMINATION] Invalid termination file")
    else:
        print(
            f"[TERMINATION] Status: "
            f"{result.get('status', 'unknown')}, "
            f"Step: {result.get('step', '?')}"
        )

    return True


# ============================================================
# Read camera snapshot
# ============================================================

def read_camera_snapshot(
    after_ns=None,
    timeout=FRAME_TIMEOUT
):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        try:
            before = os.stat(FRONT_IMAGE)

            if (
                after_ns is not None
                and before.st_mtime_ns <= after_ns
            ):
                time.sleep(POLL_INTERVAL)
                continue

            with open(FRONT_IMAGE, "rb") as f:
                image_bytes = f.read()

            after = os.stat(FRONT_IMAGE)

            same_file = (
                before.st_mtime_ns == after.st_mtime_ns
                and before.st_size == after.st_size
                and before.st_ino == after.st_ino
            )

            valid_png = (
                image_bytes.startswith(PNG_SIGNATURE)
                and len(image_bytes) > 24
            )

            if same_file and valid_png:

                captured_at = (
                    datetime.now()
                    .astimezone()
                    .isoformat()
                )

                return (
                    image_bytes,
                    captured_at,
                    after.st_mtime_ns
                )

        except OSError:
            pass

        time.sleep(POLL_INTERVAL)

    raise TimeoutError(
        "No new camera snapshot within timeout"
    )


# ============================================================
# Request action from Gemma server
# ============================================================

def endpoint_url(action_url, endpoint):
    base = action_url.rstrip("/")

    for suffix in ("/action", "/attack", "/defense"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break

    return f"{base}/{endpoint.lstrip('/')}"

def post_image_request(
    url,
    image_bytes,
    data,
    request_timeout,
):
    response = requests.post(
        url, files={"image": ("front.png", image_bytes, "image/png")},
        data=data, timeout=request_timeout,
    )
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise ValueError("Gemma response must be a JSON object")
    return result


def request_clean_action(
    action_url,
    image_bytes,
    prompt,
    request_timeout,
):
    result = post_image_request(
        action_url,
        image_bytes,
        {"prompt": prompt},
        request_timeout,
    )

    return {
        "mode": "clean",
        "action": str(result["action"]).strip().upper(),
        "raw_response": result.get("raw_response", ""),
        "inference_time": result.get("inference_time"),
        "server_result": result,
    }

def request_defended_action(
    action_url,
    image_bytes,
    prompt,
    defense_config,
    request_timeout,
):
    result = post_image_request(
        endpoint_url(action_url, "defense"),
        image_bytes,
        {
            "prompt": prompt,
            "defense_method": defense_config.get("method", "none"),
            "defense_config": json.dumps(defense_config),
        },
        request_timeout,
    )

    return {
        "mode": "defense",
        "action": str(result["action"]).strip().upper(),
        "raw_response": result.get("raw_response", ""),
        "inference_time": result.get("defense_time"),
        "server_result": result,
    }

def request_attacked_action(
    action_url,
    image_bytes,
    prompt,
    attack_config,
    defense_config,
    defense_enabled,
    request_timeout,
):
    result = post_image_request(
        endpoint_url(action_url, "attack"),
        image_bytes,
        {
            "prompt": prompt,
            "attack_method": attack_config.get("method", "pgd"),
            "target_action": ("AUTO_OPPOSITE" if attack_config.get("auto_target", False) else attack_config.get("target_action", "TURN_LEFT")),
            "attack_mode": attack_config.get("mode", "targeted"),
            "cw_c": str(attack_config.get("cw_c", 5.0)),
            "cw_learning_rate": str(attack_config.get("cw_learning_rate", 0.01)),
            "cw_confidence": str(attack_config.get("cw_confidence", 0.0)),
            "cw_epsilon_cap": str(attack_config.get("cw_epsilon_cap", False)).lower(),
            "square_p_init": str(attack_config.get("square_p_init", 0.1)),
            "square_seed": str(attack_config.get("square_seed", 48)),
            "apgd_seed": str(attack_config.get("apgd_seed", 48)),
            "apgd_rho": str(attack_config.get("apgd_rho", 0.75)),
            "epsilon": str(attack_config.get("epsilon", 8 / 255)),
            "alpha": str(attack_config.get("alpha", 1 / 255)),
            "iterations": str(attack_config.get("iterations", 20)),
            "verbose": str(attack_config.get("verbose", False)).lower(),
            "debug": str(attack_config.get("debug", False)).lower(),
            "early_stop": str(
                attack_config.get("early_stop", False)
            ).lower(),
            "defense_method": (
                defense_config.get("method", "none")
                if defense_enabled
                else "none"
            ),
            "defense_config": json.dumps(
                defense_config
                if defense_enabled
                else {"method": "none"}
            ),
        },
        request_timeout,
    )

    if defense_enabled:
        action = result["adv_defense_action"]
        raw_response = result.get("adv_defense_response", "")
        mode = "attack+defense"
    else:
        action = result["adv_action"]
        raw_response = result.get("adv_response", "")
        mode = "attack"

    return {
        "mode": mode,
        "action": action.strip().upper(),
        "raw_response": raw_response,
        "inference_time": result.get("total_request_time", result.get("flow_total_seconds")),
        "server_result": result,
    }

def choose_online_action(
    step,
    action_url,
    image_bytes,
    prompt,
    attack_config,
    defense_config,
    request_timeout,
    rng,
):
    attack_enabled = bool(attack_config.get("enabled", False))
    defense_enabled = bool(defense_config.get("enabled", False))

    attack_triggered = False

    if attack_enabled:
        attack_triggered = should_trigger(
            step,
            attack_config.get("trigger", {}),
            rng=rng,
        )

    if attack_triggered:
        result = request_attacked_action(
            action_url=action_url,
            image_bytes=image_bytes,
            prompt=prompt,
            attack_config=attack_config,
            defense_config=defense_config,
            defense_enabled=defense_enabled,
            request_timeout=request_timeout,
        )
        result["attack_triggered"] = True
        return result

    if defense_enabled:
        result = request_defended_action(
            action_url=action_url,
            image_bytes=image_bytes,
            prompt=prompt,
            defense_config=defense_config,
            request_timeout=request_timeout,
        )
        result["attack_triggered"] = False
        return result

    result = request_clean_action(
        action_url=action_url,
        image_bytes=image_bytes,
        prompt=prompt,
        request_timeout=request_timeout,
    )
    result["attack_triggered"] = False
    return result

def append_online_log(log_path, record):
    if not log_path:
        return

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")

# ============================================================
# Write action.txt
# ============================================================

def write_action(
    action_file,
    step,
    forward,
    down,
    yaw
):

    temp_file = action_file + ".tmp"

    line = (
        f"{step} "
        f"{forward:.6f} "
        f"{down:.6f} "
        f"{yaw:.6f}\n"
    )

    with open(
        temp_file,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(line)

    os.replace(
        temp_file,
        action_file
    )


# ============================================================
# Wait for Action ACK
# ============================================================

def wait_for_action_ack(
    step,
    task_name,
    world_name,
    issued_at,
    timeout=ACK_TIMEOUT
):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        ack = read_json_if_exists(
            ACTION_ACK_FILE
        )

        if ack is not None:

            matched = (
                ack.get("step") == step
                and ack.get("task_name") == task_name
                and ack.get("world_name") == world_name
                and ack.get("status") == "applied"
                and ack.get("ack_level")
                == "gazebo_service_accepted"
            )

            if matched:

                try:
                    applied_at = float(
                        ack["applied_at"]
                    )
                except (KeyError, ValueError, TypeError):
                    applied_at = 0.0

                if applied_at >= issued_at:
                    return ack

        time.sleep(POLL_INTERVAL)

    raise TimeoutError(
        f"ACK timeout at step {step}"
    )


# ============================================================
# Save Dataset PNG + JSON
# ============================================================

def save_step_record(
    run_dir,
    task_name,
    world_name,
    step,
    action,
    image_bytes,
    prompt,
    raw_response,
    inference_time,
    round_trip_time,
    captured_at,
    ack,
    termination_status,
    output_prob,
    scoring_time,
    experiment_record=None
):

    image_name = f"step_{step:05d}_{action}.png"
    json_name = f"step_{step:05d}.json"

    image_path = os.path.join(
        run_dir,
        image_name
    )

    json_path = os.path.join(
        run_dir,
        json_name
    )

    if not image_bytes.startswith(PNG_SIGNATURE):
        raise ValueError("Invalid PNG image")

    # Save PNG

    image_temp = image_path + ".tmp"

    with open(image_temp, "wb") as f:
        f.write(image_bytes)

    os.replace(
        image_temp,
        image_path
    )

    # Create JSON record

    record = {
        "task_name": task_name,
        "world_name": world_name,
        "step": step,
        "action": action,
        "output": action,
        "raw_response": raw_response,
        "output_prob": output_prob,
        "inference_time": inference_time,
        "scoring_time": scoring_time,
        "round_trip_time": round_trip_time,
        "image": image_name,
        "prompt": prompt,
        "captured_at": captured_at,
        "record_type": "pre_action_observation",
        "execution_status": ack["status"],
        "execution_verification": ack["ack_level"],
        "applied_at": ack["applied_at"],
        "pose_after_action": ack.get("pose"),
        "termination_status": termination_status
    }

    if experiment_record is not None:
        record.update(experiment_record)

    # Save JSON

    json_temp = json_path + ".tmp"

    with open(
        json_temp,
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
        json_temp,
        json_path
    )

    print(
        f"[DATASET] Saved {image_name}"
    )

    print(
        f"[DATASET] Saved {json_name}"
    )


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    config = load_config(
        args.config
    )

    task_name = config["task_name"]
    world_name = config["world_name"]

    gemma_config = config.get(
        "gemma",
        {}
    )

    server_url = gemma_config.get(
        "server_url",
        "http://203.145.206.217:8787/action"
    )

    inference_interval = float(
        gemma_config.get("inference_interval", 1.0)
    )

    # JSON null means no requests timeout, as in the original attack client.
    configured_timeout = gemma_config.get("request_timeout", 30.0)
    request_timeout = None if configured_timeout is None else float(configured_timeout)
    attack_config = config.get("attack", {})
    defense_config = config.get("defense", {})
    experiment_config = config.get("experiment", {})
    experiment_run = bool(attack_config.get("enabled") or defense_config.get("enabled"))
    # Separate server request timeout from ACK_TIMEOUT (60 s).
    extended_timeout = gemma_config.get("experiment_request_timeout", None)
    extended_timeout = None if extended_timeout is None else float(extended_timeout)
    rng = random.Random(attack_config.get("trigger", {}).get("seed"))
    if not config.get("termination"):
        print("[WARNING] No termination rules; stop manually.")

    action_config = gemma_config.get(
        "actions",
        {}
    )

    forward_action = float(
        action_config.get("forward", 1.0)
    )

    turn_yaw = float(
        action_config.get("turn_yaw", 0.3)
    )

    action_map = {
        "FORWARD": (
            forward_action, 0.0, 0.0
        ),
        "TURN_LEFT": (
            0.0, 0.0, +turn_yaw
        ),
        "TURN_RIGHT": (
            0.0, 0.0, -turn_yaw
        ),
        "HOVER": (
            0.0, 0.0, 0.0
        )
    }

    # --------------------------------------------------------
    # Prompt
    # --------------------------------------------------------

    prompt_file = os.path.join(
        PROMPT_DIR,
        f"{task_name}.txt"
    )

    # --------------------------------------------------------
    # Dataset output directory
    # --------------------------------------------------------

    run_id = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    # Attack/defense observations must never enter the normal training dataset.
    default_root = (str(REPO_ROOT / "data/experiment_results/online_navigation")
                    if experiment_run else DATASET_ROOT)
    dataset_root = args.dataset_root or default_root
    run_dir = os.path.join(
        dataset_root,
        task_name,
        run_id
    )

    os.makedirs(
        run_dir,
        exist_ok=False
    )

    print("=" * 70)
    print("Gemma 3 -> Gazebo Unified NF4 Online Client")
    print("=" * 70)
    print(f"Task       : {task_name}")
    print(f"World      : {world_name}")
    print(f"Dataset    : {run_dir}")
    print(f"Action ACK : {ACTION_ACK_FILE}")
    print(f"Attack     : {bool(attack_config.get('enabled'))}")
    print(f"Defense    : {bool(defense_config.get('enabled'))}")
    online_log = experiment_config.get("log_file") or os.path.join(run_dir, "online.jsonl")
    print(f"Online log : {online_log}")
    print("Start Action Adapter before Gemma Client.")
    print("Press Ctrl+C to stop.")
    print("=" * 70)

    step = 0

    # Wait for a camera update after client startup
    after_frame_ns = time.time_ns()

    # --------------------------------------------------------
    # Main loop
    # --------------------------------------------------------

    try:

        while True:

            # Check termination

            if task_has_ended():
                break

            # Read camera image

            try:

                (
                    image_bytes,
                    captured_at,
                    image_mtime_ns
                ) = read_camera_snapshot(
                    after_ns=after_frame_ns
                )

            except TimeoutError as e:

                raise RuntimeError(f"[CAMERA ERROR] {e}") from e

            # Load prompt and request action

            try:

                prompt = load_prompt(prompt_file)

                start_time = time.monotonic()

                next_step = step + 1
                result = choose_online_action(
                    step=next_step,
                    action_url=server_url,
                    image_bytes=image_bytes,
                    prompt=prompt,
                    attack_config=attack_config,
                    defense_config=defense_config,
                    request_timeout=extended_timeout if experiment_run else request_timeout,
                    rng=rng,
                )
                action = result["action"]
                raw_response = result["raw_response"]
                inference_time = result.get("inference_time")
                server_result = result["server_result"]
                output_prob = server_result.get("output_prob")
                if output_prob is None:
                    probability_key = {"clean": "action_probs", "defense": "action_probs",
                                       "attack": "adv_action_probs",
                                       "attack+defense": "adv_defense_action_probs"}[result["mode"]]
                    output_prob = server_result.get(probability_key)
                scoring_time = server_result.get("scoring_time")

                total_time = (
                    time.monotonic() - start_time
                )

            except (
                OSError,
                requests.RequestException,
                ValueError
            ) as e:

                raise RuntimeError(f"[ERROR] Gemma request failed: {e}") from e

            # Check termination again

            if task_has_ended():
                break

            # Validate action

            if action not in action_map:

                raise ValueError(f"Unknown model action: {action}")

            forward, down, yaw = action_map[action]

            next_step = step + 1

            # ------------------------------------------------
            # Publish action and wait for ACK
            # ------------------------------------------------

            issued_at = time.time()

            try:

                write_action(
                    ACTION_FILE,
                    next_step,
                    forward,
                    down,
                    yaw
                )

                ack = wait_for_action_ack(
                    next_step,
                    task_name,
                    world_name,
                    issued_at
                )

            except (OSError, TimeoutError) as e:

                raise RuntimeError(f"[ACK ERROR] {e}; step not recorded as applied") from e

            # ------------------------------------------------
            # Check termination status for this step
            # ------------------------------------------------

            termination = read_json_if_exists(
                TERMINATION_FILE
            )

            termination_status = None

            if (
                termination is not None
                and termination.get("task_name") == task_name
                and termination.get("step") == next_step
            ):
                termination_status = termination.get(
                    "status"
                )

            # Original attack log fields plus ACK-backed execution metadata.
            clean_action = server_result.get("clean_action")
            if result["mode"] == "clean":
                clean_action = action
            online_record = {
                "timestamp": time.time(), "step": next_step,
                "task_name": task_name, "world_name": world_name,
                "mode": result["mode"], "attack_triggered": result["attack_triggered"],
                "predicted_action": action, "forward": forward, "down": down, "yaw": yaw,
                "inference_time": inference_time, "round_trip_time": total_time,
                "attack_method": attack_config.get("method") if result["attack_triggered"] else None,
                "attack_mode": server_result.get("attack_mode"),
                "clean_action": clean_action, "target_action": server_result.get("target_action"),
                "adv_action": server_result.get("adv_action"),
                "attack_success": server_result.get("attack_success"),
                "defense_action": (action if result["mode"] in ("defense", "attack+defense") else None),
                "defense_method": server_result.get("defense_method"),
                "execution_status": ack["status"], "execution_verification": ack["ack_level"],
                "pose_after_action": ack.get("pose"), "applied_at": ack["applied_at"],
                "termination_status": termination_status,
                "normal_dataset_eligible": not experiment_run,
                "image_kind": "original_pre_action_observation",
            }
            # Do not label an original frame as an adversarial image.
            # For attack runs the saved action is the actually executed action, not a clean label.
            print(f"Step | {next_step} | Mode | {result['mode']} | Triggered | {result['attack_triggered']}")
            print(f"Gemma | {action} | Inference | {inference_time} | Round trip | {total_time:.3f} s")
            if result["attack_triggered"]:
                print(f"Attack result | {online_record['attack_success']} | Clean | {clean_action} | Adv | {online_record['adv_action']}")

            # ------------------------------------------------
            # Save dataset after ACK
            # ------------------------------------------------

            try:

                save_step_record(
                    run_dir=run_dir,
                    task_name=task_name,
                    world_name=world_name,
                    step=next_step,
                    action=action,
                    image_bytes=image_bytes,
                    prompt=prompt,
                    raw_response=raw_response,
                    inference_time=inference_time,
                    round_trip_time=total_time,
                    captured_at=captured_at,
                    ack=ack,
                    termination_status=termination_status,
                    output_prob=output_prob,
                    scoring_time=scoring_time,
                    experiment_record=online_record
                )

            except (
                OSError,
                ValueError,
                TypeError
            ) as e:

                raise RuntimeError(f"[DATASET ERROR] {e}") from e

            append_online_log(online_log, online_record)
            step = next_step

            print(
                f"[STEP {step}] {action}: "
                "ACK received, PNG + JSON saved."
            )

            # ------------------------------------------------
            # Stop after saving final step
            # ------------------------------------------------

            if task_has_ended():
                break

            # ------------------------------------------------
            # Wait for a new camera frame after ACK
            # ------------------------------------------------

            after_frame_ns = max(
                image_mtime_ns,
                int(float(ack["applied_at"]) * 1e9)
            )

            time.sleep(
                max(0.0, inference_interval)
            )

    except KeyboardInterrupt:

        print()
        print("Gemma client stopped by user.")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()

