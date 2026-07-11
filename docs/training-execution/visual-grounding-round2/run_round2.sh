#!/usr/bin/env bash
# Controlled execution wrapper. It only calls existing module train/evaluate CLIs.
set -euo pipefail

ROOT="${STARVISION_ROOT:-$(git rev-parse --show-toplevel)}"
PYTHON_BIN="${PYTHON_BIN:?Set PYTHON_BIN to the approved Python executable}"
DATA_ROOT="${DATA_ROOT:-$ROOT/datasets/VRSBench}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/modules/visual_grounding/outputs/vrsbench_round2}"
PACKAGE_DIR="$ROOT/docs/training-execution/visual-grounding-round2"
MANIFEST="$PACKAGE_DIR/immutable-manifest.json"
REQUIRED_ANCESTOR="d9c3a1e668c22fd6157db42332046e8525ed20a2"
REQUIRED_VG_TREE="db8995378b7b27d3cce13495e029fa15c796c928"
REQUIRED_GLOBAL_CONFIG="d7ec0caa093938db0e1dd9391be8cebc9d13c38d"
REQUIRED_VISION_ENCODER="61feb904fe0cbd4345b11473f49d83489225879b"
REQUIRED_MLLM_RUNTIME="87c09b0bf11f199111dd04fb90c1460748faae4f"
SPLIT_SEED=42
AUGMENTATION_SEED=42
SCREEN_SEED=42
REPLICA_SEEDS=(3407 20260710)
ALLOWED_LRS=(5e-5 1e-4 2e-4)
WORK_DIR="$OUTPUT_ROOT/shared_work"
EVAL_WORK_DIR="$OUTPUT_ROOT/evaluation_work"
MONITOR_PID=""

die() { echo "[round2-control] ERROR: $*" >&2; exit 2; }

require_allowed_lr() {
  local lr="$1"
  for candidate in "${ALLOWED_LRS[@]}"; do
    [[ "$lr" == "$candidate" ]] && return 0
  done
  die "learning rate '$lr' is outside immutable screening matrix"
}

require_replica_seed() {
  local seed="$1"
  for candidate in "${REPLICA_SEEDS[@]}"; do
    [[ "$seed" == "$candidate" ]] && return 0
  done
  die "seed '$seed' is outside approved replication seeds"
}

assert_source_identity() {
  [[ -f "$MANIFEST" ]] || die "immutable manifest not found: $MANIFEST"
  (cd "$PACKAGE_DIR" && sha256sum -c SHA256SUMS) >/dev/null || die "execution package checksum failed"
  case "$(realpath -m "$OUTPUT_ROOT")" in
    "$(realpath -m "$ROOT/modules/visual_grounding/outputs")"/*) ;;
    *) die "OUTPUT_ROOT must remain under modules/visual_grounding/outputs" ;;
  esac
  [[ "$(git -C "$ROOT" branch --show-current)" == "main" ]] || die "branch must be main"
  git -C "$ROOT" merge-base --is-ancestor "$REQUIRED_ANCESTOR" HEAD || die "required training baseline is not an ancestor of HEAD"
  [[ "$(git -C "$ROOT" rev-parse HEAD:modules/visual_grounding)" == "$REQUIRED_VG_TREE" ]] || die "visual_grounding source tree differs from locked baseline"
  [[ "$(git -C "$ROOT" rev-parse HEAD:configs/default.yaml)" == "$REQUIRED_GLOBAL_CONFIG" ]] || die "global config differs from locked baseline"
  [[ "$(git -C "$ROOT" rev-parse HEAD:shared/vision_encoder.py)" == "$REQUIRED_VISION_ENCODER" ]] || die "shared vision encoder differs from locked baseline"
  [[ "$(git -C "$ROOT" rev-parse HEAD:shared/mllm_runtime.py)" == "$REQUIRED_MLLM_RUNTIME" ]] || die "shared MLLM runtime differs from locked baseline"
  git -C "$ROOT" diff --exit-code >/dev/null || die "tracked source has unstaged changes"
  [[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=normal)" ]] || die "worktree is not clean"
  [[ -f "$ROOT/models/Qwen2-VL-2B-Instruct/preprocessor_config.json" ]] || die "local Qwen2-VL processor is missing"
  [[ -d "$DATA_ROOT/Annotations_train" && -d "$DATA_ROOT/Annotations_val" ]] || die "VRSBench annotations are missing"
}

start_monitor() {
  local target="$1"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 1 >"$target" 2>&1 &
  MONITOR_PID=$!
}

stop_monitor() {
  if [[ -n "$MONITOR_PID" ]]; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
    MONITOR_PID=""
  fi
}

capture_common_evidence() {
  local run_dir="$1"
  mkdir -p "$run_dir"
  git -C "$ROOT" rev-parse HEAD >"$run_dir/git_revision.txt"
  git -C "$ROOT" status --porcelain >"$run_dir/git_status_preflight.txt"
  sha256sum "$MANIFEST" >"$run_dir/immutable_manifest.sha256"
  cp "$ROOT/modules/visual_grounding/configs/default.yaml" "$run_dir/config_snapshot.yaml"
  cp "$MANIFEST" "$run_dir/immutable_manifest_snapshot.json"
  "$PYTHON_BIN" --version >"$run_dir/python_version.txt"
  nvidia-smi >"$run_dir/nvidia_smi_preflight.txt"
}

archive_training_artifacts() {
  local run_dir="$1"
  cp "$WORK_DIR"/grounding_head*.pth "$run_dir/"
  cp "$WORK_DIR"/training_history.jsonl "$run_dir/"
  cp "$WORK_DIR"/text_vocabulary.json "$run_dir/"
  cp -r "$WORK_DIR/manifests" "$run_dir/manifests_snapshot"
  sha256sum "$run_dir"/*.pth >"$run_dir/checkpoint_sha256.txt"
  git -C "$ROOT" status --porcelain >"$run_dir/git_status_postflight.txt"
}

prepare() {
  assert_source_identity
  local run_dir="$OUTPUT_ROOT/evidence/prepare"
  [[ ! -e "$WORK_DIR" ]] || die "shared work already exists; use a new OUTPUT_ROOT to avoid mixed evidence"
  capture_common_evidence "$run_dir"
  mkdir -p "$WORK_DIR"
  printf '%q ' "$PYTHON_BIN" -m modules.visual_grounding.scripts.train --data-root "$DATA_ROOT" --output-dir "$WORK_DIR" --batch-size 32 --num-workers 8 --split-seed "$SPLIT_SEED" --augmentation-seed "$AUGMENTATION_SEED" --prepare-only >"$run_dir/command.txt"
  start_monitor "$run_dir/resource_samples.csv"
  trap stop_monitor EXIT
  "$PYTHON_BIN" -m modules.visual_grounding.scripts.train \
    --data-root "$DATA_ROOT" --output-dir "$WORK_DIR" \
    --batch-size 32 --num-workers 8 \
    --split-seed "$SPLIT_SEED" --augmentation-seed "$AUGMENTATION_SEED" \
    --prepare-only --rebuild-manifests 2>&1 | tee "$run_dir/prepare.log"
  stop_monitor
  trap - EXIT
  git -C "$ROOT" status --porcelain >"$run_dir/git_status_postflight.txt"
}

train_run() {
  local phase="$1" lr="$2" seed="$3"
  assert_source_identity
  require_allowed_lr "$lr"
  local run_dir="$OUTPUT_ROOT/runs/$phase/lr_$lr/seed_$seed"
  capture_common_evidence "$run_dir"
  [[ -d "$WORK_DIR/feature_cache" ]] || die "shared cache missing; run prepare first"
  printf '%q ' "$PYTHON_BIN" -m modules.visual_grounding.scripts.train --data-root "$DATA_ROOT" --output-dir "$WORK_DIR" --batch-size 32 --num-workers 8 --seed "$seed" --split-seed "$SPLIT_SEED" --augmentation-seed "$AUGMENTATION_SEED" --learning-rate "$lr" --skip-cache-build >"$run_dir/command.txt"
  start_monitor "$run_dir/resource_samples_train.csv"
  trap stop_monitor EXIT
  "$PYTHON_BIN" -m modules.visual_grounding.scripts.train \
    --data-root "$DATA_ROOT" --output-dir "$WORK_DIR" \
    --batch-size 32 --num-workers 8 --seed "$seed" \
    --split-seed "$SPLIT_SEED" --augmentation-seed "$AUGMENTATION_SEED" \
    --learning-rate "$lr" --skip-cache-build 2>&1 | tee "$run_dir/train.log"
  stop_monitor
  trap - EXIT
  archive_training_artifacts "$run_dir"
}

require_final_selection() {
  local selection="$OUTPUT_ROOT/final_selection.json"
  [[ -f "$selection" ]] || die "human-approved final_selection.json is required"
  "$PYTHON_BIN" - "$selection" "$MANIFEST" <<'PY'
import hashlib
import json
import pathlib
import sys

selection = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
digest = hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest()
if selection.get("immutable_manifest_sha256") != digest:
    raise SystemExit("final selection manifest SHA mismatch")
if selection.get("selected_learning_rate") not in {"5e-5", "1e-4", "2e-4"}:
    raise SystemExit("final selection learning rate is not approved")
if not selection.get("approved_by"):
    raise SystemExit("final selection lacks human approver")
print(selection["selected_learning_rate"])
PY
}

replicate() {
  local seed="$1"
  require_replica_seed "$seed"
  local lr
  lr="$(require_final_selection)"
  train_run replicate "$lr" "$seed"
}

evaluate() {
  local phase="$1" lr="$2" seed="$3"
  assert_source_identity
  require_allowed_lr "$lr"
  local selected_lr
  selected_lr="$(require_final_selection)"
  [[ "$lr" == "$selected_lr" ]] || die "full val is only allowed for the human-approved learning rate"
  local run_dir="$OUTPUT_ROOT/runs/$phase/lr_$lr/seed_$seed"
  local checkpoint="$run_dir/grounding_head.pth"
  [[ -f "$checkpoint" ]] || die "checkpoint missing: $checkpoint"
  capture_common_evidence "$run_dir"
  mkdir -p "$EVAL_WORK_DIR"
  printf '%q ' "$PYTHON_BIN" -m modules.visual_grounding.scripts.evaluate --data-root "$DATA_ROOT" --output-dir "$EVAL_WORK_DIR" --checkpoint "$checkpoint" --batch-size 16 --num-workers 8 --failure-limit 200 --output-json "$run_dir/full_val_metrics.json" >"$run_dir/evaluate_command.txt"
  start_monitor "$run_dir/resource_samples_eval.csv"
  trap stop_monitor EXIT
  "$PYTHON_BIN" -m modules.visual_grounding.scripts.evaluate \
    --data-root "$DATA_ROOT" --output-dir "$EVAL_WORK_DIR" \
    --checkpoint "$checkpoint" --batch-size 16 --num-workers 8 \
    --failure-limit 200 --output-json "$run_dir/full_val_metrics.json" \
    2>&1 | tee "$run_dir/evaluate.log"
  stop_monitor
  trap - EXIT
  git -C "$ROOT" status --porcelain >"$run_dir/git_status_postflight.txt"
}

usage() {
  cat <<'EOF'
Usage:
  run_round2.sh prepare
  run_round2.sh screen <5e-5|1e-4|2e-4>
  run_round2.sh replicate <3407|20260710>
  run_round2.sh evaluate <screen|replicate> <5e-5|1e-4|2e-4> <seed>
EOF
}

[[ $# -ge 1 ]] || { usage; exit 2; }
case "$1" in
  prepare) [[ $# -eq 1 ]] || die "prepare takes no extra arguments"; prepare ;;
  screen) [[ $# -eq 2 ]] || die "screen requires one learning rate"; train_run screen "$2" "$SCREEN_SEED" ;;
  replicate) [[ $# -eq 2 ]] || die "replicate requires one approved seed"; replicate "$2" ;;
  evaluate) [[ $# -eq 4 ]] || die "evaluate requires phase, learning rate, and seed"; evaluate "$2" "$3" "$4" ;;
  *) usage; exit 2 ;;
esac
