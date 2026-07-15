#!/usr/bin/env bash
# The only approved Linux entry point for visual_qa round-two execution.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false

ROOT="${STARVISION_ROOT:-$(git rev-parse --show-toplevel)}"
PYTHON_BIN="${PYTHON_BIN:?Set PYTHON_BIN to the approved environment Python}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the read-only VRSBench root}"
BASE_MODEL="${BASE_MODEL:?Set BASE_MODEL to the read-only Qwen2-VL-2B-Instruct directory}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set OUTPUT_ROOT to an external writable directory}"
PACKAGE_DIR="$ROOT/docs/training-execution/visual_qa-round2"
MANIFEST="$PACKAGE_DIR/immutable-manifest.json"
SELECTION="$OUTPUT_ROOT/final_selection.json"
REQUIRED_ANCESTOR="73c3dadd8e31adcf50623a27fd288a253092470a"
SCREEN_SEED=42
REPLICA_SEEDS=(3407 20260710)
ALLOWED_CANDIDATES=(clean_uniform_v1 clean_weak_rebalance_v1)
MONITOR_PID=""
RESUME_CHECKPOINT=""

die() {
  echo "[visual-qa-round2] ERROR: $*" >&2
  exit 2
}

contains() {
  local needle="$1"
  shift
  local item
  for item in "$@"; do
    [[ "$needle" == "$item" ]] && return 0
  done
  return 1
}

blob_at_head() {
  git -C "$ROOT" rev-parse "HEAD:$1"
}

assert_blob() {
  local path="$1"
  local expected="$2"
  [[ "$(blob_at_head "$path")" == "$expected" ]] ||
    die "locked source differs: $path"
}

assert_source_identity() {
  [[ -f "$MANIFEST" ]] || die "manifest missing: $MANIFEST"
  (cd "$PACKAGE_DIR" && sha256sum -c SHA256SUMS) >/dev/null ||
    die "execution-package checksum failed"
  [[ "$(git -C "$ROOT" branch --show-current)" == "main" ]] ||
    die "branch must be main"
  git -C "$ROOT" merge-base --is-ancestor "$REQUIRED_ANCESTOR" HEAD ||
    die "required baseline is not an ancestor of HEAD"
  [[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=normal)" ]] ||
    die "worktree is not clean"
  assert_blob modules/visual_qa/scripts/train.py "4105a4ff0294035f1d6e7e8fc199f2a64ced75e0"
  assert_blob modules/visual_qa/scripts/evaluate.py "da04582f1eabc183fe14bd6fbed11a58027b0b94"
  assert_blob modules/visual_qa/src/data.py "10bfe46980dcd7fb4452d27f49c493c68b9ac681"
  assert_blob modules/visual_qa/src/module.py "ffd3dae5b79adfafe3a09f6dac95e4408fd1ecfb"
  assert_blob modules/visual_qa/src/utils.py "cee030854dd902e08c9824e5078300c20d4a6bda"
  assert_blob shared/mllm_runtime.py "87c09b0bf11f199111dd04fb90c1460748faae4f"
  assert_blob shared/generation.py "4607b476b7172108c4f9da9e52db0867abf5d255"
}

assert_mounts_and_tools() {
  [[ -x "$PYTHON_BIN" ]] || die "approved Python is not executable: $PYTHON_BIN"
  [[ -d "$DATA_ROOT" ]] || die "VRSBench root missing: $DATA_ROOT"
  [[ -f "$DATA_ROOT/VRSBench_train.json" ]] || die "VRSBench_train.json missing"
  [[ -f "$DATA_ROOT/VRSBench_EVAL_vqa.json" ]] || die "VRSBench_EVAL_vqa.json missing"
  [[ -d "$BASE_MODEL" ]] || die "base model directory missing: $BASE_MODEL"
  command -v nvidia-smi >/dev/null || die "nvidia-smi is required"
  command -v sha256sum >/dev/null || die "sha256sum is required"
  command -v realpath >/dev/null || die "realpath is required"
  local root_real output_real
  root_real="$(realpath -m "$ROOT")"
  output_real="$(realpath -m "$OUTPUT_ROOT")"
  [[ "$output_real" != "$root_real" && "$output_real" != "$root_real/"* ]] ||
    die "OUTPUT_ROOT must be outside the read-only repository"
  mkdir -p "$OUTPUT_ROOT"
  [[ -w "$OUTPUT_ROOT" ]] || die "OUTPUT_ROOT is not writable"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader |
    grep -F "NVIDIA GeForce RTX 4090" >/dev/null ||
    die "approved RTX 4090 was not detected"
}

assert_capabilities() {
  local help flag
  help="$("$PYTHON_BIN" -m modules.visual_qa.scripts.train --help)"
  for flag in --seed --split-seed --augmentation-seed --split-only \
    --dev-ratio --type-weights --validation-jsonl --checkpoint-metric \
    --save-strategy --save-steps --resume-from-checkpoint --run-dir \
    --local-files-only --init-only; do
    grep -F -- "$flag" <<<"$help" >/dev/null ||
      die "training CLI capability missing: $flag"
  done
  help="$("$PYTHON_BIN" -m modules.visual_qa.scripts.evaluate --help)"
  for flag in --generate --adapter-path --base-model --predictions \
    --references --require-complete --local-files-only; do
    grep -F -- "$flag" <<<"$help" >/dev/null ||
      die "evaluation CLI capability missing: $flag"
  done
}

capture_evidence() {
  local evidence_dir="$1"
  mkdir -p "$evidence_dir"
  git -C "$ROOT" rev-parse HEAD >"$evidence_dir/git_revision.txt"
  git -C "$ROOT" status --porcelain >"$evidence_dir/git_status.txt"
  sha256sum "$MANIFEST" >"$evidence_dir/immutable_manifest.sha256"
  (cd "$PACKAGE_DIR" && sha256sum -c SHA256SUMS) \
    >"$evidence_dir/package_checksum_check.txt"
  "$PYTHON_BIN" --version >"$evidence_dir/python_version.txt" 2>&1
  nvidia-smi >"$evidence_dir/nvidia_smi.txt"
}

write_command() {
  local destination="$1"
  shift
  printf '%q ' "$@" >"$destination"
  printf '\n' >>"$destination"
}

start_monitor() {
  local output="$1"
  nvidia-smi \
    --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv,noheader -l 1 >"$output" 2>&1 &
  MONITOR_PID=$!
}

stop_monitor() {
  if [[ -n "$MONITOR_PID" ]]; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
    MONITOR_PID=""
  fi
}

hash_artifacts() {
  local root="$1"
  local output="$2"
  local temp="${output}.tmp"
  find "$root" -type f ! -path "$output" ! -path "$temp" -print0 |
    sort -z |
    xargs -0 -r sha256sum >"$temp"
  mv "$temp" "$output"
}

next_resume_evidence_dir() {
  local evidence_root="$1" attempt=1 candidate
  while true; do
    candidate="$evidence_root/resume_$(printf '%03d' "$attempt")"
    [[ ! -e "$candidate" ]] && {
      printf '%s' "$candidate"
      return 0
    }
    attempt=$((attempt + 1))
  done
}

validate_resume_checkpoint() {
  local run_dir="$1" requested="$2" checkpoint_root checkpoint_real
  [[ -d "$run_dir" ]] || die "resume run directory is missing: $run_dir"
  [[ -d "$run_dir/training/checkpoints" ]] ||
    die "resume checkpoint root is missing: $run_dir/training/checkpoints"
  checkpoint_root="$(realpath -e "$run_dir/training/checkpoints")"
  checkpoint_real="$(realpath -e "$requested")" ||
    die "resume checkpoint does not exist: $requested"
  [[ "$checkpoint_real" == "$checkpoint_root"/checkpoint-* ]] ||
    die "resume checkpoint is outside controlled run directory"
  [[ -f "$checkpoint_real/trainer_state.json" ]] ||
    die "resume checkpoint lacks trainer_state.json: $checkpoint_real"
  printf '%s' "$checkpoint_real"
}

parse_resume_option() {
  RESUME_CHECKPOINT=""
  [[ "$#" -eq 0 ]] && return 0
  [[ "$#" -eq 2 && "$1" == "--resume-from-checkpoint" ]] ||
    die "recovery only accepts --resume-from-checkpoint <checkpoint-dir>"
  RESUME_CHECKPOINT="$2"
}

run_logged() {
  local evidence_dir="$1"
  shift
  mkdir -p "$evidence_dir"
  capture_evidence "$evidence_dir"
  write_command "$evidence_dir/command.txt" "$@"
  start_monitor "$evidence_dir/gpu.csv"
  set +e
  "$@" 2>&1 | tee "$evidence_dir/complete.log"
  local status="${PIPESTATUS[0]}"
  set -e
  stop_monitor
  git -C "$ROOT" status --porcelain >"$evidence_dir/git_status_after.txt"
  nvidia-smi >"$evidence_dir/nvidia_smi_after.txt"
  if [[ "$status" -ne 0 ]]; then
    hash_artifacts "$evidence_dir" "$evidence_dir/failure_artifacts.sha256"
    die "command failed with exit code $status; evidence: $evidence_dir"
  fi
}

preflight() {
  cd "$ROOT"
  assert_source_identity
  assert_mounts_and_tools
  assert_capabilities
  local evidence="$OUTPUT_ROOT/evidence/preflight"
  capture_evidence "$evidence"
  "$PYTHON_BIN" -m modules.visual_qa.scripts.train \
    --dry-run --dataset VRSBench --base-model "$BASE_MODEL" \
    --precision 8bit --compute-dtype bf16 --language en \
    --seed 42 --split-seed 20260713 --augmentation-seed 20260714 \
    --dev-ratio 0.1 --local-files-only \
    >"$evidence/train_dry_run.json"
  echo "preflight passed"
}

require_prepared() {
  [[ -f "$OUTPUT_ROOT/data/PREPARED" ]] ||
    die "prepare must complete before this stage"
  [[ -f "$OUTPUT_ROOT/data/manifests/train.jsonl" ]] ||
    die "train manifest missing"
  [[ -f "$OUTPUT_ROOT/data/manifests/dev.jsonl" ]] ||
    die "dev manifest missing"
}

prepare() {
  preflight
  [[ ! -e "$OUTPUT_ROOT/data" ]] ||
    die "data output already exists; do not overwrite controlled manifests"
  mkdir -p "$OUTPUT_ROOT/data"
  run_logged "$OUTPUT_ROOT/evidence/prepare/train_source" \
    "$PYTHON_BIN" -m modules.visual_qa.scripts.train \
      --prepare-only --dataset VRSBench --data-root "$DATA_ROOT" \
      --annotation-file VRSBench_train.json --language en \
      --prepared-output "$OUTPUT_ROOT/data/vrsbench_all.jsonl"
  run_logged "$OUTPUT_ROOT/evidence/prepare/split" \
    "$PYTHON_BIN" -m modules.visual_qa.scripts.train \
      --split-only --dataset VRSBench \
      --train-jsonl "$OUTPUT_ROOT/data/vrsbench_all.jsonl" \
      --manifest-dir "$OUTPUT_ROOT/data/manifests" \
      --split-seed 20260713 --augmentation-seed 20260714 --dev-ratio 0.1
  run_logged "$OUTPUT_ROOT/evidence/prepare/official_eval_references" \
    "$PYTHON_BIN" -m modules.visual_qa.scripts.train \
      --prepare-only --dataset VRSBench --data-root "$DATA_ROOT" \
      --annotation-file VRSBench_EVAL_vqa.json --language en \
      --prepared-output "$OUTPUT_ROOT/data/official_eval.jsonl"
  "$PYTHON_BIN" - "$OUTPUT_ROOT/data" <<'PY'
from collections import Counter
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
read = lambda name: [
    json.loads(line)
    for line in (root / name).read_text(encoding="utf-8").splitlines()
]
source = read("vrsbench_all.jsonl")
train = read("manifests/train.jsonl")
dev = read("manifests/dev.jsonl")
if len(source) != 85813:
    raise SystemExit(f"unexpected VRSBench source count: {len(source)}")
source_images = {row["image"] for row in source}
train_images = {row["image"] for row in train}
dev_images = {row["image"] for row in dev}
if len(source_images) != 20260:
    raise SystemExit(f"unexpected VRSBench image count: {len(source_images)}")
if train_images & dev_images:
    raise SystemExit("train/dev image leakage detected")
expected_types = {
    "object_category", "presence", "quantity", "color", "shape",
    "size", "position", "direction", "scene", "reasoning",
}
def type_counts(rows):
    return dict(sorted(Counter(
        str(row.get("question_type") or "scene") for row in rows
    ).items()))
source_type_counts = type_counts(source)
train_type_counts = type_counts(train)
dev_type_counts = type_counts(dev)
missing_types = {
    scope: sorted(expected_types - set(counts))
    for scope, counts in {
        "source": source_type_counts,
        "train": train_type_counts,
        "dev": dev_type_counts,
    }.items()
}
if any(missing_types.values()):
    raise SystemExit(
        "canonical type coverage failure; inspect recursive "
        f"Annotations_train sidecars: {missing_types}"
    )
for scope, rows in {"source": source, "train": train, "dev": dev}.items():
    ids = [str(row.get("id") or "") for row in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise SystemExit(f"duplicate or missing sample IDs in {scope} manifest")
summary = {
    "source_samples": len(source),
    "source_images": len(source_images),
    "train_samples": len(train),
    "dev_samples": len(dev),
    "train_images": len(train_images),
    "dev_images": len(dev_images),
    "image_overlap": 0,
    "source_type_counts": source_type_counts,
    "train_type_counts": train_type_counts,
    "dev_type_counts": dev_type_counts,
    "unique_sample_ids": True,
}
(root / "data_audit.json").write_text(
    json.dumps(summary, indent=2) + "\n",
    encoding="utf-8",
)
PY
  hash_artifacts "$OUTPUT_ROOT/data" "$OUTPUT_ROOT/data/SHA256SUMS"
  touch "$OUTPUT_ROOT/data/PREPARED"
  echo "prepare passed; controlled manifests are frozen"
}

init_only() {
  preflight
  require_prepared
  local evidence="$OUTPUT_ROOT/evidence/init_only"
  [[ ! -e "$evidence/complete.log" ]] || die "init-only evidence already exists"
  run_logged "$evidence" \
    "$PYTHON_BIN" -m modules.visual_qa.scripts.train \
      --dataset VRSBench \
      --train-jsonl "$OUTPUT_ROOT/data/manifests/train.jsonl" \
      --validation-jsonl "$OUTPUT_ROOT/data/manifests/dev.jsonl" \
      --base-model "$BASE_MODEL" \
      --output "$OUTPUT_ROOT/init_only_unused_adapter" \
      --run-dir "$OUTPUT_ROOT/init_only_unused_run" \
      --language en --precision 8bit --compute-dtype bf16 \
      --lora-r 64 --lora-alpha 128 --epochs 1 --batch-size 4 \
      --gradient-accumulation-steps 2 --learning-rate 0.0001 \
      --seed 42 --split-seed 20260713 --augmentation-seed 20260714 \
      --checkpoint-metric eval_loss --max-train-samples 8 \
      --max-dev-samples 4 --local-files-only --init-only
  touch "$OUTPUT_ROOT/INIT_ONLY_PASSED"
}

candidate_weights() {
  case "$1" in
    clean_uniform_v1) printf '%s' "" ;;
    clean_weak_rebalance_v1)
      printf '%s' "direction=4,reasoning=2,size=2,position=1.5,object_category=1.5"
      ;;
    *) die "candidate is not immutable: $1" ;;
  esac
}

train_candidate() {
  local candidate="$1" seed="$2" phase="$3" resume_checkpoint="$4"
  local run_dir="$OUTPUT_ROOT/runs/$phase/$candidate/seed_$seed"
  local evidence_dir
  if [[ -z "$resume_checkpoint" ]]; then
    [[ ! -e "$run_dir" ]] ||
      die "run directory already exists; resume needs an explicit checkpoint: $run_dir"
    evidence_dir="$run_dir/evidence/train"
  else
    resume_checkpoint="$(validate_resume_checkpoint "$run_dir" "$resume_checkpoint")"
    [[ ! -e "$run_dir/adapter" ]] ||
      die "adapter already exists; training recovery is not permitted: $run_dir/adapter"
    evidence_dir="$(next_resume_evidence_dir "$run_dir/evidence")"
  fi
  local weights
  weights="$(candidate_weights "$candidate")"
  local command=(
    "$PYTHON_BIN" -m modules.visual_qa.scripts.train
    --dataset VRSBench
    --train-jsonl "$OUTPUT_ROOT/data/manifests/train.jsonl"
    --validation-jsonl "$OUTPUT_ROOT/data/manifests/dev.jsonl"
    --base-model "$BASE_MODEL"
    --output "$run_dir/adapter"
    --run-dir "$run_dir/training"
    --language en --precision 8bit --compute-dtype bf16
    --lora-r 64 --lora-alpha 128
    --epochs 1 --batch-size 4 --gradient-accumulation-steps 2
    --learning-rate 0.0001 --warmup-ratio 0.03 --weight-decay 0
    --save-strategy steps --save-steps 500 --save-total-limit 3
    --seed "$seed" --split-seed 20260713 --augmentation-seed 20260714
    --checkpoint-metric eval_loss --local-files-only
  )
  [[ -z "$weights" ]] || command+=(--type-weights "$weights")
  [[ -z "$resume_checkpoint" ]] ||
    command+=(--resume-from-checkpoint "$resume_checkpoint")
  run_logged "$evidence_dir" "${command[@]}"
  hash_artifacts "$run_dir/adapter" "$run_dir/adapter.SHA256SUMS"
}

screen() {
  local candidate="$1" resume_checkpoint="$2"
  contains "$candidate" "${ALLOWED_CANDIDATES[@]}" ||
    die "candidate is not approved: $candidate"
  preflight
  require_prepared
  [[ -f "$OUTPUT_ROOT/INIT_ONLY_PASSED" ]] ||
    die "init-only must pass before screening"
  train_candidate "$candidate" "$SCREEN_SEED" screen "$resume_checkpoint"
  local run_dir="$OUTPUT_ROOT/runs/screen/$candidate/seed_$SCREEN_SEED"
  run_logged "$run_dir/evidence/dev_evaluate" \
    "$PYTHON_BIN" -m modules.visual_qa.scripts.evaluate \
      --generate --dataset VRSBench \
      --references "$OUTPUT_ROOT/data/manifests/dev.jsonl" \
      --predictions "$run_dir/dev_predictions.jsonl" \
      --output "$run_dir/dev_metrics.json" \
      --adapter-path "$run_dir/adapter" --base-model "$BASE_MODEL" \
      --device cuda:0 --precision int4 --language en --local-files-only \
      --require-complete
  hash_artifacts "$run_dir" "$run_dir/RUN_SHA256SUMS"
  echo "screen completed for $candidate"
  if [[ -f "$OUTPUT_ROOT/runs/screen/clean_uniform_v1/seed_42/RUN_SHA256SUMS" &&
        -f "$OUTPUT_ROOT/runs/screen/clean_weak_rebalance_v1/seed_42/RUN_SHA256SUMS" ]]; then
    echo "both candidates completed; STOP and wait for human final_selection.json"
  fi
}

selected_candidate() {
  "$PYTHON_BIN" - "$SELECTION" "$MANIFEST" <<'PY'
import hashlib
import json
import pathlib
import sys

selection_path = pathlib.Path(sys.argv[1])
manifest_path = pathlib.Path(sys.argv[2])
if not selection_path.is_file():
    raise SystemExit("human final_selection.json is required")
selection = json.loads(selection_path.read_text(encoding="utf-8"))
digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
if selection.get("immutable_manifest_sha256") != digest:
    raise SystemExit("selection manifest SHA256 mismatch")
candidate = selection.get("selected_candidate")
if candidate not in {"clean_uniform_v1", "clean_weak_rebalance_v1"}:
    raise SystemExit("selected candidate is not approved")
if not selection.get("approved_by") or not selection.get("approved_at_utc"):
    raise SystemExit("selection lacks human approver or timestamp")
if selection.get("reuse_selected_seed_42_screen_adapter") is not True:
    raise SystemExit("selection must explicitly approve seed-42 screen adapter reuse")
print(candidate)
PY
}

require_selection() {
  [[ -f "$OUTPUT_ROOT/runs/screen/clean_uniform_v1/seed_42/RUN_SHA256SUMS" ]] ||
    die "uniform screen evidence missing"
  [[ -f "$OUTPUT_ROOT/runs/screen/clean_weak_rebalance_v1/seed_42/RUN_SHA256SUMS" ]] ||
    die "rebalance screen evidence missing"
  selected_candidate >/dev/null
}

replicate() {
  local seed="$1" resume_checkpoint="$2"
  contains "$seed" "${REPLICA_SEEDS[@]}" ||
    die "replication seed is not approved: $seed"
  preflight
  require_prepared
  require_selection
  local candidate
  candidate="$(selected_candidate)"
  train_candidate "$candidate" "$seed" replicate "$resume_checkpoint"
  echo "replication completed for seed $seed"
}

adapter_for_seed() {
  local candidate="$1" seed="$2"
  if [[ "$seed" == "42" ]]; then
    printf '%s' "$OUTPUT_ROOT/runs/screen/$candidate/seed_42/adapter"
  else
    printf '%s' "$OUTPUT_ROOT/runs/replicate/$candidate/seed_$seed/adapter"
  fi
}

evaluate_final() {
  local seed="$1"
  contains "$seed" 42 "${REPLICA_SEEDS[@]}" ||
    die "evaluation seed is not approved: $seed"
  preflight
  require_prepared
  require_selection
  local candidate adapter run_dir
  candidate="$(selected_candidate)"
  adapter="$(adapter_for_seed "$candidate" "$seed")"
  [[ -d "$adapter" ]] || die "approved adapter is missing: $adapter"
  run_dir="$OUTPUT_ROOT/runs/final_eval/$candidate/seed_$seed"
  [[ ! -e "$run_dir" ]] || die "final evaluation directory already exists"
  mkdir -p "$run_dir"
  run_logged "$run_dir/evidence" \
    "$PYTHON_BIN" -m modules.visual_qa.scripts.evaluate \
      --generate --dataset VRSBench \
      --references "$OUTPUT_ROOT/data/official_eval.jsonl" \
      --predictions "$run_dir/predictions.jsonl" \
      --output "$run_dir/metrics.json" \
      --adapter-path "$adapter" --base-model "$BASE_MODEL" \
      --device cuda:0 --precision int4 --language en --local-files-only \
      --require-complete
  hash_artifacts "$run_dir" "$run_dir/RUN_SHA256SUMS"
  echo "full official evaluation completed for seed $seed"
}

usage() {
  cat <<'EOF'
Usage:
  run_round2.sh preflight
  run_round2.sh prepare
  run_round2.sh init
  run_round2.sh screen <clean_uniform_v1|clean_weak_rebalance_v1> [--resume-from-checkpoint <checkpoint-dir>]
  run_round2.sh replicate <3407|20260710> [--resume-from-checkpoint <checkpoint-dir>]
  run_round2.sh evaluate <42|3407|20260710>
EOF
}

[[ $# -ge 1 ]] || {
  usage
  exit 2
}

case "$1" in
  preflight)
    [[ $# -eq 1 ]] || die "preflight takes no arguments"
    preflight
    ;;
  prepare)
    [[ $# -eq 1 ]] || die "prepare takes no arguments"
    prepare
    ;;
  init)
    [[ $# -eq 1 ]] || die "init takes no arguments"
    init_only
    ;;
  screen)
    [[ $# -eq 2 || $# -eq 4 ]] || die "screen needs one candidate and optional recovery checkpoint"
    parse_resume_option "${@:3}"
    screen "$2" "$RESUME_CHECKPOINT"
    ;;
  replicate)
    [[ $# -eq 2 || $# -eq 4 ]] || die "replicate needs one seed and optional recovery checkpoint"
    parse_resume_option "${@:3}"
    replicate "$2" "$RESUME_CHECKPOINT"
    ;;
  evaluate)
    [[ $# -eq 2 ]] || die "evaluate needs one seed"
    evaluate_final "$2"
    ;;
  *)
    usage
    exit 2
    ;;
esac
