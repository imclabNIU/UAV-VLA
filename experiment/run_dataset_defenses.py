#!/usr/bin/env python3
"""Batch-evaluate existing VLA-UAV defenses on dataset folders.

Run from project root: python3 experiment/run_dataset_defenses.py --root /workspace/data --prompt-file /workspace/gazebo/prompts/task2_approach.txt
Uses existing core.model_runtime.ModelRuntime and defense.runner.run_defense.
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFENSES = {
    "jpeg": {"method": "jpeg", "quality": 75},
    "bit_depth": {"method": "bit_depth", "bits": 5},
    "gaussian_blur": {"method": "gaussian_blur", "radius": 1.0},
    "v2": {"method": "v2", "beta": 10.0, "views": {
        "bit_depth": {"bits": 5},
        "gaussian_blur": {"radius": 1.0},
        "jpeg": {"quality": 75},
    }},
    "v2_uniform": {"method": "v2_uniform", "views": {
        "bit_depth": {"bits": 5},
        "gaussian_blur": {"radius": 1.0},
        "jpeg": {"quality": 75},
    }},
}
ATTACKS = ("pgd_result", "cw_result", "square_result")
FIELDS = (
    "dataset", "attack", "iterations", "defense", "sample_id", "clean_path", "adv_path",
    "clean_action", "adv_action", "clean_defense_action", "adv_defense_action",
    "action_changed_before", "action_changed_after", "clean_preserved",
    "adversarial_recovery", "attack_neutralized", "target_action", "targeted_success_before",
    "targeted_success_after", "target_correct_recovery", "clean_inference_seconds",
    "adv_inference_seconds", "clean_defense_seconds", "adv_defense_seconds", "status", "error",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run 5 defenses for every dataset/attack/iteration")
    p.add_argument("--root", required=True, help="Parent directory containing datasetA, datasetB ...")
    p.add_argument("--prompt-file", help="Optional fallback prompt if no dataset-specific prompt is found")
    p.add_argument("--prompts-dir", default="/workspace/gazebo/prompts", help="Directory containing <dataset_base>.txt, e.g. A.txt shared by A and A_target")
    p.add_argument("--iterations", default="20,50,100", help="Comma-separated iterations or 'all'")
    p.add_argument("--datasets", nargs="*", help="Optional dataset names; default discovers all datasets")
    p.add_argument("--defenses", nargs="+", choices=tuple(DEFENSES),
                   help="Optional defense selection, e.g. --defenses v2_uniform; default runs all")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Show exact outputs, without model/GPU")
    p.add_argument("--quality", type=int, default=75)
    p.add_argument("--bits", type=int, default=5)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=10.0)
    return p.parse_args(argv)


def read_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB").copy()


def find_pairs(imgdir):
    """Supports images/{clean,adv}.png and images/00001/{clean,adv}.png."""
    if not imgdir.is_dir():
        return []
    folders = [imgdir] + sorted(x for x in imgdir.iterdir() if x.is_dir())
    return [("single" if x == imgdir else x.name, x / "clean.png", x / "adv.png")
            for x in folders if (x / "clean.png").is_file() and (x / "adv.png").is_file()]


def load_target(sample_folder, iteration_folder, sample_id):
    """Optional per-sample metadata; never infer target action from clean action."""
    for path in (sample_folder / "checkpoint_result.json", sample_folder / "result.json",
                 iteration_folder / "images" / sample_id / "checkpoint_result.json"):
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                target = data.get("target_action") or data.get("target")
                if target:
                    return str(target).upper()
            except (ValueError, OSError):
                pass
    return ""


def discover(root, dataset_filter, allowed_iters):
    candidates = [root / name for name in dataset_filter] if dataset_filter else sorted(root.iterdir())
    found = []
    for dataset in candidates:
        if not dataset.is_dir() or dataset.name.endswith("_defense"):
            continue
        for attack in ATTACKS:
            attack_dir = dataset / attack
            if not attack_dir.is_dir():
                continue
            for iteration_dir in sorted(attack_dir.iterdir(), key=lambda d: (not d.name.isdigit(), int(d.name) if d.name.isdigit() else d.name)):
                if not iteration_dir.is_dir() or not iteration_dir.name.isdigit():
                    continue
                if allowed_iters is not None and iteration_dir.name not in allowed_iters:
                    continue
                pairs = find_pairs(iteration_dir / "images")
                if not pairs:
                    print(f"[WARN] No paired clean.png / adv.png: {iteration_dir / 'images'}", flush=True)
                    continue
                found.append((dataset, attack, iteration_dir, pairs))
    return found


def prompt_base_name(dataset_name):
    """Map attack variants back to the original dataset prompt filename.

    E.g. A, A_target, A-2-255, A-4-255, A-2-255_target all use A.txt.
    Only strip the exact supported suffixes from the end of the name.
    """
    base = dataset_name.removesuffix("_target")
    return re.sub(r"-(?:2|4)-255$", "", base)


def resolve_prompt(dataset, prompts_dir, fallback):
    base_name = prompt_base_name(dataset.name)
    candidates = [prompts_dir / f"{base_name}.txt", dataset / "prompt.txt"]
    if fallback is not None:
        candidates.append(fallback)
    for path in candidates:
        if path.is_file():
            content = path.read_text(encoding="utf-8-sig").strip()
            if content:
                return content, path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Missing prompt for '{dataset.name}' (base '{base_name}'). Checked: {searched}")


def defended(runtime, image, prompt, config):
    from defense.runner import run_defense
    start = time.perf_counter()
    result = run_defense(image=image, prompt=prompt, processor=runtime.processor,
                         model=runtime.model, valid_actions=runtime.valid_actions,
                         defense_config=config)
    return result, time.perf_counter() - start


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Root does not exist: {root}")
    if args.iterations.strip().lower() == "all":
        allowed_iters = None
    else:
        allowed_iters = {v.strip() for v in args.iterations.split(",") if v.strip()}
        if not allowed_iters or any(not v.isdigit() for v in allowed_iters):
            raise SystemExit("--iterations must be comma-separated integers or 'all'")
    if not 1 <= args.quality <= 100 or args.bits < 1 or args.bits > 8 or args.radius < 0 or args.beta <= 0:
        raise SystemExit("Invalid defense parameters")
    configs = {
        "jpeg": {"method": "jpeg", "quality": args.quality},
        "bit_depth": {"method": "bit_depth", "bits": args.bits},
        "gaussian_blur": {"method": "gaussian_blur", "radius": args.radius},
        "v2": {"method": "v2", "beta": args.beta, "views": {
            "bit_depth": {"bits": args.bits}, "gaussian_blur": {"radius": args.radius},
            "jpeg": {"quality": args.quality}}},
        "v2_uniform": {"method": "v2_uniform", "views": {
            "bit_depth": {"bits": args.bits}, "gaussian_blur": {"radius": args.radius},
            "jpeg": {"quality": args.quality}}},
    }
    if args.defenses:
        configs = {name: configs[name] for name in dict.fromkeys(args.defenses)}
    fallback = Path(args.prompt_file).expanduser().resolve() if args.prompt_file else None
    prompts_dir = Path(args.prompts_dir).expanduser().resolve()
    groups = discover(root, args.datasets, allowed_iters)
    if not groups:
        print("[WARN] No matching datasets/pairs found. Check directory names and images layout.")
        return
    jobs = []
    for dataset, attack, iteration_dir, pairs in groups:
        for defense in configs:
            dest = root / f"{dataset.name}_defense" / attack / iteration_dir.name / defense / "defense_eval.csv"
            jobs.append((dataset, attack, iteration_dir, pairs, defense, dest))
            print(f"[PLAN] {len(pairs):3d} pair(s): {dest}")
    print(f"[PLAN] {len(groups)} attack/iteration groups; {len(jobs)} defense CSVs")
    # Verify and print the prompt mapping even during dry-run.
    prompts = {}
    for dataset in dict.fromkeys(dataset for dataset, _, _, _ in groups):
        content, path = resolve_prompt(dataset, prompts_dir, fallback)
        prompts[dataset] = content
        print(f"[PROMPT] {dataset.name} -> {path}")
    if args.dry_run:
        return
    pending = {(dataset, attack, iteration_dir): [] for dataset, attack, iteration_dir, _ in groups}
    for dataset, attack, iteration_dir, pairs, defense, dest in jobs:
        if dest.exists() and not args.overwrite:
            print(f"[SKIP] Existing CSV: {dest}")
            continue
        pending[(dataset, attack, iteration_dir)].append((defense, dest))
    if not any(pending.values()):
        print("No pending work. Use --overwrite to replace existing CSVs.")
        return
    from core.model_runtime import ModelRuntime
    runtime = ModelRuntime()  # Load Gemma only once.
    count = 0
    for dataset, attack, iteration_dir, pairs in groups:
        active = pending[(dataset, attack, iteration_dir)]
        if not active:
            continue
        prompt = prompts[dataset]
        print(f"\n[GROUP] {dataset.name}/{attack}/{iteration_dir.name}: {len(pairs)} image pairs")
        baselines = {}
        for sid, cp, ap in pairs:
            try:
                clean_img, adv_img = read_rgb(cp), read_rgb(ap)
                clean = runtime.infer(clean_img, prompt, include_scores=False)
                adv = runtime.infer(adv_img, prompt, include_scores=False)
                baselines[sid] = {"clean_img": clean_img, "adv_img": adv_img,
                                  "clean_action": clean["action"], "adv_action": adv["action"],
                                  "clean_seconds": clean["time"], "adv_seconds": adv["time"]}
            except Exception as e:
                baselines[sid] = {"error": f"{type(e).__name__}: {e}"}
        for defense, dest in active:
            rows = []
            for sid, cp, ap in pairs:
                row = dict(dataset=dataset.name, attack=attack, iterations=iteration_dir.name,
                           defense=defense, sample_id=sid, clean_path=str(cp), adv_path=str(ap),
                           status="ok", error="")
                b = baselines[sid]
                if "error" in b:
                    row.update(status="error", error=b["error"])
                    rows.append(row)
                    continue
                clean_action, adv_action = b["clean_action"], b["adv_action"]
                target = load_target(cp.parent, iteration_dir, sid)
                row.update(clean_action=clean_action, adv_action=adv_action,
                           target_action=target, clean_inference_seconds=b["clean_seconds"],
                           adv_inference_seconds=b["adv_seconds"])
                try:
                    cd, ct = defended(runtime, b["clean_img"], prompt, configs[defense])
                    ad, at = defended(runtime, b["adv_img"], prompt, configs[defense])
                    ca, aa = cd["action"], ad["action"]
                    before = adv_action != clean_action
                    after = aa != clean_action
                    targeted_before = bool(target and target != clean_action and adv_action == target)
                    targeted_after = bool(target and target != clean_action and aa == target)
                    row.update(clean_defense_action=ca, adv_defense_action=aa,
                               action_changed_before=before, action_changed_after=after,
                               clean_preserved=ca == clean_action,
                               adversarial_recovery=bool(before and aa == clean_action),
                               attack_neutralized=bool(before and not after),
                               targeted_success_before=targeted_before if target else "",
                               targeted_success_after=targeted_after if target else "",
                               target_correct_recovery=bool(targeted_before and aa == clean_action) if target else "",
                               clean_defense_seconds=ct, adv_defense_seconds=at)
                except Exception as e:
                    row.update(status="error", error=f"{type(e).__name__}: {e}")
                    print(f"  [ERROR] {sid}/{defense}: {row['error']}", flush=True)
                rows.append(row)
            save_rows(dest, rows)
            count += 1
            print(f"[SAVED] {dest} ({sum(r['status']=='ok' for r in rows)}/{len(rows)} ok)")
    print(f"\n[DONE] Wrote {count} CSV files. Action comparisons use model predictions, not ground truth.")


if __name__ == "__main__":
    main()
