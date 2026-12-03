"""Offline experiment runner for clean, attack-generation, and defense workflows.

This runner is intended to execute on the GB10/model side because it loads the
shared Gemma runtime directly.  It does not depend on Gazebo or the online
control loop.
"""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image

from attack.runner import run_attack
from core.model_runtime import ModelRuntime
from defense.runner import run_defense
from experiment.dataset import list_step_images, pair_clean_and_adversarial
from experiment.evaluation import evaluate_sample, summarize_rows


WORKFLOWS = (
    "clean_baseline",
    "attack_generate",
    "defense_eval",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="VLA-UAV offline experiment runner"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to offline experiment JSON config",
    )
    return parser.parse_args()


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_text(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Prompt file is empty: {path}")
    return text


def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def save_csv(rows, path):
    if not rows:
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def output_paths(config, workflow):
    output = config.get("output", {})
    output_dir = Path(
        output.get("output_dir", "/workspace/data/experiment_results")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    return (
        output_dir / output.get("csv_name", f"{workflow}.csv"),
        output_dir / output.get("json_name", f"{workflow}.json"),
    )


def run_clean_baseline(config, runtime, prompt):
    clean_dir = config["data"]["clean_dir"]
    samples = list_step_images(clean_dir)
    rows = []

    for sample in samples:
        image = load_image(sample["path"])
        result = runtime.infer(image, prompt, include_scores=True)

        rows.append(
            {
                "image": sample["filename"],
                "step": sample["step"],
                "ground_truth": sample["ground_truth"],
                "predicted_action": result["action"],
                "correct": result["action"] == sample["ground_truth"],
                "inference_time": result["time"],
            }
        )

    accuracy = (
        sum(1 for row in rows if row["correct"]) / len(rows)
        if rows
        else None
    )

    return rows, {
        "workflow": "clean_baseline",
        "total": len(rows),
        "clean_accuracy": accuracy,
    }


def extract_pgd_stats(raw_result):
    stats = {}

    for key in ("initial_loss", "final_loss", "linf", "l2"):
        value = raw_result.get(key)

        if hasattr(value, "item"):
            value = value.item()

        stats[f"pgd_{key}"] = value

    return stats


def run_attack_generate(config, runtime, prompt):
    data = config["data"]
    clean_dir = data["clean_dir"]
    adv_dir = Path(
        data.get(
            "adv_output_dir",
            "/workspace/data/generated_attacks",
        )
    )
    adv_dir.mkdir(parents=True, exist_ok=True)

    attack_config = config["attack"]
    samples = list_step_images(clean_dir)
    rows = []

    for sample in samples:
        clean_image = load_image(sample["path"])
        clean = runtime.infer(clean_image, prompt, include_scores=True)

        attack = run_attack(
            image=clean_image,
            prompt=prompt,
            processor=runtime.processor,
            model=runtime.model,
            device=runtime.device,
            attack_config=attack_config,
        )

        adv_path = adv_dir / sample["filename"]
        attack["image"].save(adv_path)

        adv = runtime.infer(
            attack["image"],
            prompt,
            include_scores=True,
        )

        target_action = attack["target_action"]
        attack_success = (
            clean["action"] != target_action
            and adv["action"] == target_action
        )

        rows.append(
            {
                "image": sample["filename"],
                "step": sample["step"],
                "ground_truth": sample["ground_truth"],
                "target_action": target_action,
                "clean_action": clean["action"],
                "adv_action": adv["action"],
                "attack_success": attack_success,
                "epsilon": attack["config"]["epsilon"],
                "alpha": attack["config"]["alpha"],
                "iterations": attack["config"]["iterations"],
                "clean_inference_time": clean["time"],
                "attack_time": attack["time"],
                "adv_inference_time": adv["time"],
                **extract_pgd_stats(attack["raw"]),
            }
        )

    attack_successes = sum(
        1 for row in rows if row["attack_success"]
    )

    summary = {
        "workflow": "attack_generate",
        "total": len(rows),
        "targeted_attack_success_rate": (
            attack_successes / len(rows)
            if rows
            else None
        ),
        "adv_output_dir": str(adv_dir),
    }

    return rows, summary


def run_defense_eval(config, runtime, prompt):
    data = config["data"]
    pairs = pair_clean_and_adversarial(
        data["clean_dir"],
        data["adv_dir"],
    )

    defense_config = config["defense"]
    attack_config = config.get("attack", {})
    target_action = attack_config.get("target_action")

    if not target_action:
        raise ValueError(
            "defense_eval requires attack.target_action so existing "
            "targeted-attack metrics keep their current definition"
        )

    target_action = target_action.strip().upper()
    rows = []

    for pair in pairs:
        clean_image = load_image(pair["clean_path"])
        adv_image = load_image(pair["adv_path"])

        clean = runtime.infer(clean_image, prompt, include_scores=True)
        adv = runtime.infer(adv_image, prompt, include_scores=True)

        clean_defense = run_defense(
            image=clean_image,
            prompt=prompt,
            processor=runtime.processor,
            model=runtime.model,
            valid_actions=runtime.valid_actions,
            defense_config=defense_config,
        )
        adv_defense = run_defense(
            image=adv_image,
            prompt=prompt,
            processor=runtime.processor,
            model=runtime.model,
            valid_actions=runtime.valid_actions,
            defense_config=defense_config,
        )

        metrics = evaluate_sample(
            clean_action=clean["action"],
            clean_defense_action=clean_defense["action"],
            adv_action=adv["action"],
            adv_defense_action=adv_defense["action"],
            ground_truth_action=pair["ground_truth"],
            target_action=target_action,
        )
        print("=="*30)
        print(f"Sample: {pair['filename']}, Step: {pair['step']}")
        print(f"Defense : {clean_defense['method']}")
        print(f"Clean Action: {clean['action']}, Clean Defense Action: {clean_defense['action']}")
        print(f"Adv Action: {adv['action']}, Adv Defense Action: {adv_defense['action']}")
        print("=="*30)                                                  

        rows.append(
            {
                "image": pair["filename"],
                "step": pair["step"],
                "ground_truth": pair["ground_truth"],
                "target_action": target_action,
                "defense_method": clean_defense["method"],
                "clean_action": clean["action"],
                "clean_defense_action": clean_defense["action"],
                "adv_action": adv["action"],
                "adv_defense_action": adv_defense["action"],
                **metrics,
                "clean_inference_time": clean["time"],
                "adv_inference_time": adv["time"],
            }
        )

    summary = summarize_rows(rows)
    summary["workflow"] = "defense_eval"

    return rows, summary


def main():
    args = parse_args()
    config = load_json(args.config)

    if config.get("mode", "offline") != "offline":
        raise ValueError("offline_runner requires mode=offline")

    workflow = config.get("workflow")
    if workflow not in WORKFLOWS:
        raise ValueError(
            f"Unsupported offline workflow: {workflow}. "
            f"Supported: {WORKFLOWS}"
        )

    prompt_file = config.get("prompt_file")
    if not prompt_file:
        raise ValueError("offline config requires prompt_file")

    prompt = load_text(prompt_file)
    runtime = ModelRuntime()

    runners = {
        "clean_baseline": run_clean_baseline,
        "attack_generate": run_attack_generate,
        "defense_eval": run_defense_eval,
    }

    rows, summary = runners[workflow](config, runtime, prompt)
    csv_path, json_path = output_paths(config, workflow)

    save_csv(rows, csv_path)
    save_json(
        {
            "summary": summary,
            "rows": rows,
        },
        json_path,
    )

    print("=" * 70)
    print("VLA-UAV OFFLINE EXPERIMENT")
    print("=" * 70)
    print(f"Workflow : {workflow}")
    print(f"Samples  : {len(rows)}")
    print(f"CSV      : {csv_path}")
    print(f"JSON     : {json_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
