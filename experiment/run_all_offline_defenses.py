#!/usr/bin/env python3
"""Evaluate existing VLA-UAV defenses on saved clean.png / adv.png pairs.

Run from /workspace:
  python3 experiment/run_all_offline_defenses.py

Only the project's existing ModelRuntime and defense.runner.run_defense are used.
No attack is regenerated. No labels are fabricated.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ATTACKS = ("apgd", "cw", "pgd", "square")
ITERATIONS = (20, 50, 100)
DEFENSES = {
    "jpeg": {"method": "jpeg", "quality": 75},
    "bit_depth": {"method": "bit_depth", "bits": 5},
    "gaussian_blur": {"method": "gaussian_blur", "radius": 1.0},
    "v2": {
        "method": "v2", "beta": 10.0,
        "views": {
            "bit_depth": {"bits": 5},
            "gaussian_blur": {"radius": 1.0},
            "jpeg": {"quality": 75},
        },
    },
    "v2_uniform": {
        "method": "v2_uniform",
        "views": {
            "bit_depth": {"bits": 5},
            "gaussian_blur": {"radius": 1.0},
            "jpeg": {"quality": 75},
        },
    },
}
FIELDS = (
    "attack", "defense", "iterations", "sample_id", "clean_path", "adv_path",
    "clean_action", "adv_action", "clean_defense_action", "adv_defense_action",
    "attack_success_before_defense", "attack_success_after_defense",
    "clean_preserved", "attack_neutralized", "clean_action_recovered",
    "clean_inference_seconds", "adv_inference_seconds",
    "clean_defense_seconds", "adv_defense_seconds", "status", "error",
)


def args_parser():
    parser = argparse.ArgumentParser(description="Run configured defenses on saved attack groups")
    parser.add_argument("--base-dir", default="/workspace/data/1110")
    parser.add_argument("--output-dir", default="/workspace/data/experiment_results")
    parser.add_argument("--prompt-file", default="/workspace/gazebo/prompts/task2_approach.txt")
    parser.add_argument("--samples", type=int, default=10, help="Scan image folders 00001..N")
    parser.add_argument("--dry-run", action="store_true", help="List input/output files without loading Gemma")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing result CSVs")
    return parser.parse_args()


def read_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB").copy()


def find_groups(base, n):
    groups = []
    for attack in ATTACKS:
        for iterations in ITERATIONS:
            imgdir = base / f"{attack}_searchv2" / str(iterations) / "images"
            samples = []
            for index in range(1, n + 1):
                sample_id = f"{index:05d}"
                folder = imgdir / sample_id
                clean, adv = folder / "clean.png", folder / "adv.png"
                if clean.is_file() and adv.is_file():
                    samples.append((sample_id, clean, adv))
                else:
                    missing = [str(p) for p in (clean, adv) if not p.is_file()]
                    print(f"[SKIP] {attack}/{iterations}/{sample_id}: missing {', '.join(missing)}", flush=True)
            groups.append((attack, iterations, samples))
    return groups


def infer(runtime, image, prompt):
    return runtime.infer(image, prompt, include_scores=False)


def defended(runtime, image, prompt, config):
    from defense.runner import run_defense
    start = time.perf_counter()
    result = run_defense(
        image=image, prompt=prompt, processor=runtime.processor,
        model=runtime.model, valid_actions=runtime.valid_actions,
        defense_config=config,
    )
    return result, time.perf_counter() - start


def get_baselines(runtime, samples, prompt):
    # Infer clean/adv once per sample, not four times for four defenses.
    baseline = {}
    for sample_id, clean_path, adv_path in samples:
        print(f"  [BASE] {sample_id}", flush=True)
        try:
            clean_image, adv_image = read_rgb(clean_path), read_rgb(adv_path)
            clean = infer(runtime, clean_image, prompt)
            adv = infer(runtime, adv_image, prompt)
            baseline[sample_id] = {
                "clean_image": clean_image, "adv_image": adv_image,
                "clean_action": clean["action"], "adv_action": adv["action"],
                "clean_inference_seconds": clean["time"],
                "adv_inference_seconds": adv["time"],
            }
        except Exception as exc:
            baseline[sample_id] = {"error": f"{type(exc).__name__}: {exc}"}
    return baseline


def save_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    args = args_parser()
    if args.samples < 1:
        raise SystemExit("--samples must be at least 1")
    base, output = Path(args.base_dir), Path(args.output_dir)
    groups = find_groups(base, args.samples)
    if args.dry_run:
        for attack, iterations, samples in groups:
            for defense in DEFENSES:
                dest = output / f"{attack}_{defense}_{iterations}.csv"
                print(f"{dest}   ({len(samples)}/{args.samples} image pairs)")
        return
    prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if not prompt:
        raise SystemExit(f"Empty prompt file: {args.prompt_file}")
    output.mkdir(parents=True, exist_ok=True)
    # Import only when actually running, so --dry-run works without CUDA/HF.
    from core.model_runtime import ModelRuntime
    runtime = ModelRuntime()
    total_csv = 0
    for attack, iterations, samples in groups:
        pending = {name: output / f"{attack}_{name}_{iterations}.csv" for name in DEFENSES}
        pending = {name: path for name, path in pending.items() if args.overwrite or not path.exists()}
        if not pending:
            print(f"[SKIP] {attack}/{iterations}: all defense CSVs exist", flush=True)
            continue
        print(f"\n[GROUP] {attack}/{iterations}: {len(samples)} image pairs", flush=True)
        baseline = get_baselines(runtime, samples, prompt)
        for defense, dest in pending.items():
            rows = []
            print(f"  [DEFENSE] {defense} -> {dest}", flush=True)
            for sample_id, clean_path, adv_path in samples:
                base_result = baseline[sample_id]
                row = {
                    "attack": attack, "defense": defense, "iterations": iterations,
                    "sample_id": sample_id, "clean_path": str(clean_path),
                    "adv_path": str(adv_path), "status": "ok", "error": "",
                }
                if "error" in base_result:
                    row.update(status="error", error=base_result["error"])
                    rows.append(row)
                    continue
                clean_action, adv_action = base_result["clean_action"], base_result["adv_action"]
                row.update({
                    "clean_action": clean_action, "adv_action": adv_action,
                    "clean_inference_seconds": base_result["clean_inference_seconds"],
                    "adv_inference_seconds": base_result["adv_inference_seconds"],
                })
                try:
                    clean_defense, clean_seconds = defended(runtime, base_result["clean_image"], prompt, DEFENSES[defense])
                    adv_defense, adv_seconds = defended(runtime, base_result["adv_image"], prompt, DEFENSES[defense])
                    cd, ad = clean_defense["action"], adv_defense["action"]
                    success_before = clean_action in runtime.valid_actions and adv_action in runtime.valid_actions and adv_action != clean_action
                    success_after = clean_action in runtime.valid_actions and ad in runtime.valid_actions and ad != clean_action
                    row.update({
                        "clean_defense_action": cd, "adv_defense_action": ad,
                        "attack_success_before_defense": success_before,
                        "attack_success_after_defense": success_after,
                        "clean_preserved": cd == clean_action,
                        "attack_neutralized": success_before and not success_after,
                        "clean_action_recovered": success_before and ad == clean_action,
                        "clean_defense_seconds": clean_seconds,
                        "adv_defense_seconds": adv_seconds,
                    })
                except Exception as exc:
                    row.update(status="error", error=f"{type(exc).__name__}: {exc}")
                    print(f"    [ERROR] {sample_id}: {row['error']}", flush=True)
                rows.append(row)
            save_csv(dest, rows)
            total_csv += 1
            print(f"    Saved {len(rows)} rows (success: {sum(r['status']=='ok' for r in rows)})", flush=True)
    print(f"\nFinished. Created {total_csv} CSV files in {output}")
    print("Note: success indicators compare model actions, not ground-truth labels.")


if __name__ == "__main__":
    main()
