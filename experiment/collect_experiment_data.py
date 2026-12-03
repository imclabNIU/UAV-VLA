#!/usr/bin/env python3
"""Collect VLA-UAV attack/defense experiment evidence into one shareable ZIP.

Standard-library only. Raw CSV/JSON/TXT files are retained, plus a combined
CSV with provenance; no rates are inferred from unknown column meanings.
"""
import argparse
import csv
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ATTACK_RE = re.compile(r"^(pgd|cw|c&w|square)(?:[_-].*)?$", re.I)
STEPS_RE = re.compile(r"^\d+$")
DEFENSE_ALIASES = {"jpeg", "jpeg_compression", "gaussian_blur", "gaussian", "bit_depth", "bitdepth", "v2", "jpeg_blur", "jpeg_gaussian", "none"}
EXCLUDED_DIRS = {"__pycache__", ".git", ".venv", "venv", "node_modules"}
VALID_EXTS = {".csv", ".json", ".txt", ".tsv"}
META_KEYS = ["source_file", "dataset", "task_group", "attack_mode", "epsilon", "attack", "budget", "budget_type", "defense", "file_type", "source_row"]


def source_context(path: Path, root: Path) -> dict:
    rel = path.relative_to(root)
    parts = rel.parts
    attack_pos = next((i for i, p in enumerate(parts[:-1]) if ATTACK_RE.match(p)), None)
    attack = parts[attack_pos] if attack_pos is not None else ""
    dataset = parts[attack_pos - 1] if attack_pos is not None and attack_pos > 0 else (parts[0] if len(parts) > 1 else "")
    defense_dataset = dataset.endswith("_defense")
    ds_original = dataset[:-8] if defense_dataset else dataset
    targeted = ds_original.endswith("_target")
    task_group = re.sub(r"-(?:2|4|8|16)-255$", "", ds_original.removesuffix("_target"))
    epsilon_m = re.search(r"-(2|4|8|16)-255(?:_target)?$", ds_original)
    epsilon = (epsilon_m.group(1) + "/255") if epsilon_m else ""
    if any(x in attack.lower() for x in ("targeted", "_target")):
        targeted = True
    budget = ""
    defense = ""
    if attack_pos is not None:
        for part in parts[attack_pos + 1:-1]:
            if not budget and STEPS_RE.fullmatch(part):
                budget = part
            if part.lower() in DEFENSE_ALIASES:
                defense = part.lower()
    if defense_dataset and not defense:
        # a CSV named jpeg_defense_eval.csv may contain defense info in its name
        low = path.stem.lower()
        defense = next((v for v in DEFENSE_ALIASES if low.startswith(v + "_") or low == v), "")
    budget_type = "queries" if attack.lower().startswith("square") else ("iterations" if attack else "")
    return {"source_file": rel.as_posix(), "dataset": ds_original, "task_group": task_group,
            "attack_mode": "targeted" if targeted else "untargeted", "epsilon": epsilon,
            "attack": attack, "budget": budget, "budget_type": budget_type,
            "defense": defense or ("unidentified" if defense_dataset else "none"),
            "file_type": "defense" if defense_dataset else "attack"}


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as f:
        sample = f.read(16384)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(f, dialect=dialect)
        if not reader.fieldnames:
            return [], []
        fields = [str(x or f"unnamed_{i}") for i, x in enumerate(reader.fieldnames)]
        rows = []
        for row in reader:
            rows.append({fields[i]: row.get(key, "") for i, key in enumerate(reader.fieldnames)})
        return fields, rows


def make_csv(rows: list, columns: list) -> bytes:
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode("utf-8-sig")


def main():
    p = argparse.ArgumentParser(description="Package VLA-UAV defense and attack results for experiment table analysis")
    p.add_argument("--root", required=True, type=Path, help="Parent directory containing all datasets and *_defense folders")
    p.add_argument("--out", type=Path, default=None, help="Output ZIP file (default: <root>/VLA_UAV_experiment_bundle.zip)")
    p.add_argument("--include-images", action="store_true", help="Include PNG/JPG files (can make ZIP very large)")
    p.add_argument("--max-file-mb", type=float, default=100.0, help="Max per-file size; use 0 to disable")
    p.add_argument("--dry-run", action="store_true", help="Preview inventory; do not create ZIP")
    args = p.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        p.error(f"root does not exist: {root}")
    output = (args.out.expanduser() if args.out else root / "VLA_UAV_experiment_bundle.zip").resolve()
    if args.max_file_mb < 0:
        p.error("--max-file-mb must be >= 0")
    allowed_ext = VALID_EXTS | ({".png", ".jpg", ".jpeg"} if args.include_images else set())
    inventory, combined_rows, columns, skipped, errors = [], [], [], [], []
    counts = Counter()
    candidates = sorted((f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in allowed_ext
                         and not any(part in EXCLUDED_DIRS or part.endswith("_collector_output") for part in f.relative_to(root).parts)
                         and f.resolve() != output), key=lambda x: x.as_posix())
    accepted = []
    for f in candidates:
        rel = f.relative_to(root).as_posix()
        size = f.stat().st_size
        if args.max_file_mb and size > args.max_file_mb * 1024 * 1024:
            skipped.append({"file": rel, "reason": "over_max_file_mb", "size_bytes": size})
            continue
        info = source_context(f, root)
        entry = {**info, "size_bytes": size, "extension": f.suffix.lower()}
        inventory.append(entry)
        accepted.append(f)
        counts[info["file_type"]] += 1
        if f.suffix.lower() not in {".csv", ".tsv"}:
            continue
        try:
            names, records = read_csv(f)
            for col in names:
                if col not in columns:
                    columns.append(col)
            for idx, record in enumerate(records, 1):
                # Never silently overwrite source columns called 'dataset', etc.
                row = {f"data__{k}" if k in META_KEYS else k: v for k, v in record.items()}
                row.update(info)
                row["source_row"] = idx
                combined_rows.append(row)
        except Exception as exc:
            errors.append({"file": rel, "error": str(exc)})
    merged_columns = META_KEYS + [c for c in columns if c not in META_KEYS] + [f"data__{c}" for c in columns if c in META_KEYS]
    pair_count = Counter((v["dataset"], v["attack"], v["budget"], v["defense"], v["file_type"]) for v in inventory if v["extension"] in {".csv", ".tsv"})
    inventory_summary = [{"dataset": k[0], "attack": k[1], "budget": k[2], "defense": k[3], "file_type": k[4], "csv_files": n} for k, n in sorted(pair_count.items())]
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "source_root": str(root),
                "files_in_bundle": len(accepted), "csv_rows_combined": len(combined_rows),
                "files_by_type": dict(counts), "warnings": ["Task grouping and targeted mode are inferred from directory names; verify against actual config/JSON.",
                "CSV columns retain original field names; no attack success or recovery rates are recomputed.",
                "Missing experimental configurations are not assumed to have been run.",
                "Image files are excluded by default.",
                "If this ZIP is shared, inspect prompts/JSON files for private metadata."],
                "skipped": skipped, "csv_read_errors": errors}
    print(f"[ROOT] {root}")
    print(f"[FOUND] {len(accepted)} files; {len(combined_rows)} CSV rows; {len(skipped)} skipped; {len(errors)} CSV read errors")
    for k, count in sorted(counts.items()):
        print(f"  {k}: {count} files")
    print(f"[GROUPS] {len(inventory_summary)} CSV groups")
    if args.dry_run:
        for entry in inventory_summary[:30]:
            print(" ", entry)
        if len(inventory_summary) > 30:
            print(f"  ... {len(inventory_summary) - 30} more")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    if not accepted:
        print("[WARNING] No input CSV/JSON/TXT files found. Check --root.", file=sys.stderr)
        return 2
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for f in accepted:
            z.write(f, "raw/" + f.relative_to(root).as_posix())
        z.writestr("00_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        z.writestr("01_file_inventory.csv", make_csv(inventory, [*META_KEYS[:-1], "size_bytes", "extension"]))
        z.writestr("02_csv_group_summary.csv", make_csv(inventory_summary, ["dataset", "attack", "budget", "defense", "file_type", "csv_files"]))
        z.writestr("03_all_csv_rows.csv", make_csv(combined_rows, merged_columns))
        z.writestr("README.txt", "VLA-UAV experiment evidence bundle\nraw/: original CSV/JSON/TXT retained at original relative paths\n00_manifest.json: counts and quality checks\n01_file_inventory.csv: file-level metadata\n02_csv_group_summary.csv: number of CSV files per experimental condition (NOT measured success rate)\n03_all_csv_rows.csv: flattened CSV rows with provenance\nDo not calculate aggregate percentages by taking unweighted averages of different groups.\n".encode("utf-8"))
    print(f"[DONE] {output} ({output.stat().st_size / 1048576:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
