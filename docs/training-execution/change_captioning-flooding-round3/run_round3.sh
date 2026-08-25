#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="${STARVISION_ROOT:-$(git -C "$PACKAGE_DIR" rev-parse --show-toplevel)}"
PYTHON_BIN="${PYTHON_BIN:?PYTHON_BIN is required}"
MIXED_TRAIN_JSONL="${MIXED_TRAIN_JSONL:?MIXED_TRAIN_JSONL is required}"
MIXED_DEV_JSONL="${MIXED_DEV_JSONL:?MIXED_DEV_JSONL is required}"
IMAGE_ROOT="${IMAGE_ROOT:?IMAGE_ROOT is required}"
RUN_ID="${RUN_ID:?RUN_ID is required}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/modules/change_captioning/outputs/flooding-mixed-round3/$RUN_ID}"
CONTRACT="$PACKAGE_DIR/training_contract.json"
STAGE="${1:?usage: run_round3.sh <preflight|train>}"

EXPECTED_PARENT="$ROOT/modules/change_captioning/outputs/flooding-mixed-round3"
case "$OUTPUT_ROOT" in
  "$EXPECTED_PARENT"/*) ;;
  *) printf 'ERROR: OUTPUT_ROOT must be below %s\n' "$EXPECTED_PARENT" >&2; exit 2 ;;
esac

run_preflight() {
  "$PYTHON_BIN" "$PACKAGE_DIR/preflight_mixed.py" \
    --contract "$CONTRACT" \
    --train-jsonl "$MIXED_TRAIN_JSONL" \
    --eval-jsonl "$MIXED_DEV_JSONL" \
    --image-root "$IMAGE_ROOT" \
    --output-root "$OUTPUT_ROOT"
}

case "$STAGE" in
  preflight)
    run_preflight
    ;;
  train)
    [[ -f "$OUTPUT_ROOT/preflight.json" ]] || { printf 'ERROR: run preflight first\n' >&2; exit 2; }
    "$PYTHON_BIN" -m modules.change_captioning.scripts.train \
      --train-jsonl "$MIXED_TRAIN_JSONL" \
      --eval-jsonl "$MIXED_DEV_JSONL" \
      --image-root "$IMAGE_ROOT" \
      --output "$OUTPUT_ROOT/adapter" \
      --language en \
      --changed-pair-weight 1.0 \
      --epochs 3 \
      --batch-size 4 \
      --gradient-accumulation-steps 1 \
      --learning-rate 1e-4 \
      --use-4bit \
      --precision bf16 \
      --lora-r 64 \
      --lora-alpha 128 \
      --model-seed 42 \
      --max-caption-tokens 150 \
      --early-stopping-patience 1
    ;;
  *)
    printf 'ERROR: stage must be preflight or train\n' >&2
    exit 2
    ;;
esac
