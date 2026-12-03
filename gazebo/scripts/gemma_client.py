import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import requests


REPO_ROOT = Path(__file__).resolve().parents[2]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.triggers import should_trigger


FRONT_IMAGE = "/workspace/data/live/front.png"
ACTION_FILE = "/workspace/data/live/action.txt"
PROMPT_DIR = "/workspace/gazebo/prompts"


VALID_ACTIONS = (
    "FORWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "HOVER",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gemma 3 -> Gazebo online experiment client"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to task configuration JSON file",
    )
    return parser.parse_args()


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_prompt(prompt_file):
    with open(prompt_file, "r", encoding="utf-8") as handle:
        prompt = handle.read().strip()

    if not prompt:
        raise ValueError(f"Prompt file is empty: {prompt_file}")

    return prompt


def endpoint_url(action_url, endpoint):
    base = action_url.rstrip("/")

    for suffix in ("/action", "/attack", "/defense"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break

    return f"{base}/{endpoint.lstrip('/')}"


def post_image_request(
    url,
    image_path,
    data,
    request_timeout,
):
    with open(image_path, "rb") as image_file:
        files = {
            "image": (
                os.path.basename(image_path),
                image_file,
                "image/png",
            )
        }

        response = requests.post(
            url,
            files=files,
            data=data,
            timeout=request_timeout,
        )

    response.raise_for_status()
    return response.json()


def request_clean_action(
    action_url,
    image_path,
    prompt,
    request_timeout,
):
    result = post_image_request(
        action_url,
        image_path,
        {"prompt": prompt},
        request_timeout,
    )

    return {
        "mode": "clean",
        "action": result.get("action", "HOVER").strip().upper(),
        "raw_response": result.get("raw_response", ""),
        "inference_time": result.get("inference_time"),
        "server_result": result,
    }


def request_defended_action(
    action_url,
    image_path,
    prompt,
    defense_config,
    request_timeout,
):
    result = post_image_request(
        endpoint_url(action_url, "defense"),
        image_path,
        {
            "prompt": prompt,
            "defense_method": defense_config.get("method", "none"),
            "defense_config": json.dumps(defense_config),
        },
        request_timeout,
    )

    return {
        "mode": "defense",
        "action": result.get("action", "HOVER").strip().upper(),
        "raw_response": result.get("raw_response", ""),
        "inference_time": result.get("defense_time"),
        "server_result": result,
    }


def request_attacked_action(
    action_url,
    image_path,
    prompt,
    attack_config,
    defense_config,
    defense_enabled,
    request_timeout,
):
    result = post_image_request(
        endpoint_url(action_url, "attack"),
        image_path,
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
        action = result.get("adv_defense_action", "HOVER")
        raw_response = result.get("adv_defense_response", "")
        mode = "attack+defense"
    else:
        action = result.get("adv_action", "HOVER")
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
    image_path,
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
            image_path=image_path,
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
            image_path=image_path,
            prompt=prompt,
            defense_config=defense_config,
            request_timeout=request_timeout,
        )
        result["attack_triggered"] = False
        return result

    result = request_clean_action(
        action_url=action_url,
        image_path=image_path,
        prompt=prompt,
        request_timeout=request_timeout,
    )
    result["attack_triggered"] = False
    return result


def write_action(
    action_file,
    step,
    forward,
    down,
    yaw,
):
    temp_file = action_file + ".tmp"

    line = (
        f"{step} "
        f"{forward:.6f} "
        f"{down:.6f} "
        f"{yaw:.6f}\n"
    )

    with open(temp_file, "w") as handle:
        handle.write(line)

    os.replace(temp_file, action_file)


def append_online_log(log_path, record):
    if not log_path:
        return

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def main():
    args = parse_args()
    config = load_config(args.config)

    task_name = config["task_name"]
    gemma_config = config.get("gemma", {})

    action_url = gemma_config.get(
        "server_url",
        "http://203.145.206.217:8787/action",
    )
    inference_interval = gemma_config.get("inference_interval", 1.0)
    request_timeout = gemma_config.get("request_timeout", None)

    attack_config = config.get("attack", {})
    defense_config = config.get("defense", {})
    experiment_config = config.get("experiment", {})

    action_config = gemma_config.get("actions", {})
    forward_action = action_config.get("forward", 1.0)
    turn_yaw = action_config.get("turn_yaw", 0.3)

    action_map = {
        "FORWARD": (forward_action, 0.0, 0.0),
        "TURN_LEFT": (0.0, 0.0, +turn_yaw),
        "TURN_RIGHT": (0.0, 0.0, -turn_yaw),
        "HOVER": (0.0, 0.0, 0.0),
    }

    prompt_file = os.path.join(
        PROMPT_DIR,
        f"{task_name}.txt",
    )

    trigger_seed = attack_config.get("trigger", {}).get("seed")
    rng = random.Random(trigger_seed)
    online_log = experiment_config.get("log_file")

    print("=" * 70)
    print("Gemma 3 -> Gazebo Online Experiment Client")
    print("=" * 70)
    print(f"Config       : {args.config}")
    print(f"Task         : {task_name}")
    print(f"Server       : {action_url}")
    print(f"Attack       : {attack_config.get('enabled', False)}")
    print(f"Defense      : {defense_config.get('enabled', False)}")
    print(f"Front image  : {FRONT_IMAGE}")
    print(f"Prompt file  : {prompt_file}")
    print(f"Action file  : {ACTION_FILE}")
    print(f"Online log   : {online_log}")
    print("=" * 70)

    step = 0

    try:
        while True:
            if not os.path.exists(FRONT_IMAGE):
                time.sleep(0.2)
                continue

            try:
                prompt = load_prompt(prompt_file)
            except Exception as exc:
                print(f"[ERROR] Failed to load prompt: {exc}")
                time.sleep(1.0)
                continue

            current_step = step + 1
            request_start = time.perf_counter()

            try:
                result = choose_online_action(
                    step=current_step,
                    action_url=action_url,
                    image_path=FRONT_IMAGE,
                    prompt=prompt,
                    attack_config=attack_config,
                    defense_config=defense_config,
                    request_timeout=request_timeout,
                    rng=rng,
                )
            except Exception as exc:
                print(f"[ERROR] Gemma request failed: {exc}")
                time.sleep(1.0)
                continue

            round_trip = time.perf_counter() - request_start
            action = result["action"]

            if action not in action_map:
                print(f"[WARNING] Unknown action: {action}")
                action = "HOVER"

            forward, down, yaw = action_map[action]
            step = current_step

            write_action(
                ACTION_FILE,
                step,
                forward,
                down,
                yaw,
            )

            record = {
                "timestamp": time.time(),
                "step": step,
                "mode": result["mode"],
                "attack_triggered": result["attack_triggered"],
                "predicted_action": action,
                "forward": forward,
                "down": down,
                "yaw": yaw,
                "inference_time": result.get("inference_time"),
                "round_trip_time": round_trip,
                "attack_method": attack_config.get("method") if result["attack_triggered"] else None,
                "attack_mode": result.get("server_result", {}).get("attack_mode"),
                "clean_action": result.get("server_result", {}).get("clean_action"),
                "target_action": result.get("server_result", {}).get("target_action"),
                "adv_action": result.get("server_result", {}).get("adv_action"),
                "attack_success": result.get("server_result", {}).get("attack_success"),
            }
            append_online_log(online_log, record)

            print()
            print("-" * 70)
            print(f"Step       | {step}")
            print(f"Mode       | {result['mode']}")
            print(f"Triggered  | {result['attack_triggered']}")
            print(f"Gemma raw  | {result['raw_response']}")
            print(f"Gemma      | {action}")
            print(
                "Action     | "
                f"forward={forward:+.2f} "
                f"down={down:+.2f} "
                f"yaw={yaw:+.2f}"
            )
            if result.get("inference_time") is not None:
                print(
                    f"Inference  | "
                    f"{result['inference_time']:.3f} s"
                )
            print(f"Round trip | {round_trip:.3f} s")

            time.sleep(inference_interval)

    except KeyboardInterrupt:
        print()
        print("=" * 70)
        print("Gemma client stopped.")
        print("=" * 70)


if __name__ == "__main__":
    main()
