#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE_DIR=""
OUTPUT_ROOT="data/11102/new"
METHOD="all"
LIMIT=50
AUTO_TARGET=false
ITERATIONS=""
CHECKPOINTS=""
POSITIONAL=()
while (($#)); do
  case "$1" in
    --auto-target) AUTO_TARGET=true; shift ;;
    --method) [[ $# -ge 2 ]] || { echo "--method needs a value" >&2; exit 2; }; METHOD="$2"; shift 2 ;;
    --iterations) [[ $# -ge 2 ]] || { echo "--iterations needs a value" >&2; exit 2; }; ITERATIONS="$2"; shift 2 ;;
    --checkpoints) [[ $# -ge 2 ]] || { echo "--checkpoints needs a value" >&2; exit 2; }; CHECKPOINTS="$2"; shift 2 ;;
    --limit) [[ $# -ge 2 ]] || { echo "--limit needs a value" >&2; exit 2; }; LIMIT="$2"; shift 2 ;;
    -h|--help) echo "Usage: bash attack/run_all_checkpoint_attacks.sh [image_dir] [output_root] [--method pgd|cw|square|all] [--limit 10] [--auto-target] [--iterations 200] [--checkpoints 20,50,100,200]"; exit 0 ;;
    --*) echo "Unknown argument: $1" >&2; exit 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done
if ((${#POSITIONAL[@]} > 2)); then echo 'Too many positional arguments' >&2; exit 2; fi
if ((${#POSITIONAL[@]} >= 1)); then IMAGE_DIR="${POSITIONAL[0]}"; fi
if ((${#POSITIONAL[@]} >= 2)); then OUTPUT_ROOT="${POSITIONAL[1]}"; fi
case "$METHOD" in
  all) METHODS=(pgd cw square) ;;
  pgd|cw|square) METHODS=("$METHOD") ;;
  *) echo "Invalid --method: $METHOD" >&2; exit 2 ;;
esac
for M in "${METHODS[@]}"; do
  CMD=(python3 attack/attack_checkpoint_batch_client.py --config "attack/configs/batch_${M}_untargeted.json" --output-root "$OUTPUT_ROOT" --limit "$LIMIT")
  if [[ -n "$IMAGE_DIR" ]]; then CMD+=(--image-dir "$IMAGE_DIR"); fi
  if [[ "$AUTO_TARGET" == true ]]; then CMD+=(--auto-target); fi
  if [[ -n "$ITERATIONS" ]]; then CMD+=(--iterations "$ITERATIONS"); fi
  if [[ -n "$CHECKPOINTS" ]]; then CMD+=(--checkpoints "$CHECKPOINTS"); fi
  echo "[$M] mode=$([[ "$AUTO_TARGET" == true ]] && echo targeted || echo untargeted) limit=$LIMIT"
  "${CMD[@]}"
done
