#!/usr/bin/env bash
# Controlled visual-grounding round-two execution wrapper for Linux RTX 4090.
set -euo pipefail

ROOT="${STARVISION_ROOT:-$(git rev-parse --show-toplevel)}"
PYTHON_BIN="${PYTHON_BIN:?Set PYTHON_BIN to the approved Python executable}"
DATA_ROOT="${DATA_ROOT:-$ROOT/datasets/VRSBench}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/modules/visual_grounding/outputs/vrsbench_round2}"
APPROVAL_ROOT="${APPROVAL_ROOT:-}"
PACKAGE_DIR="$ROOT/docs/training-execution/visual-grounding-round2"
MANIFEST="$PACKAGE_DIR/immutable-manifest.json"
REQUIRED_ANCESTOR="d9c3a1e668c22fd6157db42332046e8525ed20a2"
SPLIT_SEED=42
AUGMENTATION_SEED=42
SCREEN_SEED=42
REPLICA_SEEDS=(3407 20260710)
ALLOWED_LRS=(5e-5 1e-4 2e-4)
WORK_DIR="$OUTPUT_ROOT/shared_work"
EVAL_WORK_DIR="$OUTPUT_ROOT/evaluation_work"
MONITOR_PID=""
CURRENT_EVIDENCE_DIR=""
CURRENT_ARTIFACT_DIR=""

die() { echo "[round2-control] ERROR: $*" >&2; exit 2; }

assert_blob() {
  local path="$1" expected="$2"
  [[ "$(git -C "$ROOT" rev-parse "HEAD:$path")" == "$expected" ]] ||
    die "locked source blob differs from immutable manifest: $path"
}

require_allowed_lr() {
  local lr="$1"
  local candidate
  for candidate in "${ALLOWED_LRS[@]}"; do
    [[ "$lr" == "$candidate" ]] && return 0
  done
  die "learning rate '$lr' is outside immutable screening matrix"
}

require_replica_seed() {
  local seed="$1"
  local candidate
  for candidate in "${REPLICA_SEEDS[@]}"; do
    [[ "$seed" == "$candidate" ]] && return 0
  done
  die "seed '$seed' is outside approved replication seeds"
}

assert_source_identity() {
  [[ -f "$MANIFEST" ]] || die "immutable manifest not found: $MANIFEST"
  (cd "$PACKAGE_DIR" && sha256sum -c SHA256SUMS) >/dev/null ||
    die "execution package checksum failed"
  case "$(realpath -m "$OUTPUT_ROOT")" in
    "$(realpath -m "$ROOT/modules/visual_grounding/outputs")"/*) ;;
    *) die "OUTPUT_ROOT must remain under modules/visual_grounding/outputs" ;;
  esac
  [[ "$(git -C "$ROOT" branch --show-current)" == "main" ]] ||
    die "branch must be main"
  git -C "$ROOT" merge-base --is-ancestor "$REQUIRED_ANCESTOR" HEAD ||
    die "required training baseline is not an ancestor of HEAD"
  assert_blob "configs/default.yaml" "d7ec0caa093938db0e1dd9391be8cebc9d13c38d"
  assert_blob "configs/loader.py" "d3842d49d4f9fc1c4fee5f3661b32f13d0469328"
  assert_blob "shared/vision_encoder.py" "61feb904fe0cbd4345b11473f49d83489225879b"
  assert_blob "shared/mllm_runtime.py" "87c09b0bf11f199111dd04fb90c1460748faae4f"
  assert_blob "modules/visual_grounding/configs/default.yaml" "8843ca6ae176b3efa0e1b8e4b140785714ea47d1"
  assert_blob "modules/visual_grounding/configs/eval.yaml" "5ae23a30befe300b949b4cd9a822bdaa6cacbad5"
  assert_blob "modules/visual_grounding/scripts/train.py" "7122b81e8dd39490cf85101c713fde5a49c0d550"
  assert_blob "modules/visual_grounding/scripts/evaluate.py" "bf1d4bf52d01ed76946f21e45b9832ac8d5e343c"
  assert_blob "modules/visual_grounding/src/augmentation.py" "5e9a7fdddcfb264c487789a797b3ca58060a992a"
  assert_blob "modules/visual_grounding/src/data.py" "92304280fdf6b68a4efae232f129e08e656ebc45"
  assert_blob "modules/visual_grounding/src/metrics.py" "ef1f302f30ad2855034e5b4a2b2b0f2945e4d4cb"
  assert_blob "modules/visual_grounding/src/model.py" "078ef1a2f3836ddd771703ad108a32fac51492c1"
  assert_blob "modules/visual_grounding/src/training.py" "f9d64a1a8665987f8f1c2b5059a541a851c2e540"
  assert_blob "modules/visual_grounding/src/utils.py" "f18ad5544f02204f2cb8e17c7931a8f3b5478e8b"
  git -C "$ROOT" diff --exit-code >/dev/null ||
    die "tracked source has unstaged changes"
  [[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=normal)" ]] ||
    die "worktree is not clean"
  [[ -f "$ROOT/models/Qwen2-VL-2B-Instruct/preprocessor_config.json" ]] ||
    die "local Qwen2-VL processor is missing"
  [[ -d "$DATA_ROOT/Annotations_train" && -d "$DATA_ROOT/Annotations_val" ]] ||
    die "VRSBench annotations are missing"
}

start_monitor() {
  local target="$1"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
    --format=csv,noheader -l 1 >"$target" 2>&1 &
  MONITOR_PID=$!
}

stop_monitor() {
  if [[ -n "$MONITOR_PID" ]]; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
    MONITOR_PID=""
  fi
}

record_attempt_status() {
  local status="$1"
  [[ -n "$CURRENT_EVIDENCE_DIR" ]] || return 0
  mkdir -p "$CURRENT_EVIDENCE_DIR"
  printf '%s\n' "$status" >"$CURRENT_EVIDENCE_DIR/exit_code.txt"
  git -C "$ROOT" status --porcelain \
    >"$CURRENT_EVIDENCE_DIR/git_status_postflight.txt" || true
  nvidia-smi >"$CURRENT_EVIDENCE_DIR/nvidia_smi_postflight.txt" 2>&1 || true
  if [[ -n "$CURRENT_ARTIFACT_DIR" && -d "$CURRENT_ARTIFACT_DIR" ]]; then
    find "$CURRENT_ARTIFACT_DIR" -maxdepth 2 -type f -name '*.pth' -print0 |
      sort -z | xargs -0 -r sha256sum \
      >"$CURRENT_EVIDENCE_DIR/partial_checkpoint_sha256.txt" || true
  fi
}

on_exit() {
  local status=$?
  stop_monitor
  record_attempt_status "$status"
  exit "$status"
}
trap on_exit EXIT

capture_common_evidence() {
  local evidence_dir="$1"
  mkdir -p "$evidence_dir"
  git -C "$ROOT" rev-parse HEAD >"$evidence_dir/git_revision.txt"
  git -C "$ROOT" status --porcelain >"$evidence_dir/git_status_preflight.txt"
  sha256sum "$MANIFEST" >"$evidence_dir/immutable_manifest.sha256"
  cp "$ROOT/modules/visual_grounding/configs/default.yaml" \
    "$evidence_dir/config_snapshot.yaml"
  cp "$MANIFEST" "$evidence_dir/immutable_manifest_snapshot.json"
  "$PYTHON_BIN" --version >"$evidence_dir/python_version.txt"
  nvidia-smi >"$evidence_dir/nvidia_smi_preflight.txt"
}

next_attempt_dir() {
  local parent="$1" kind="$2" count
  mkdir -p "$parent/$kind"
  count="$(find "$parent/$kind" -mindepth 1 -maxdepth 1 \
    -type d -name 'attempt_*' | wc -l)"
  printf '%s/%s/attempt_%03d\n' "$parent" "$kind" "$((count + 1))"
}

create_run_identity() {
  local target="$1" phase="$2" lr="$3" seed="$4"
  "$PYTHON_BIN" - "$target" "$MANIFEST" "$WORK_DIR" \
    "$phase" "$lr" "$seed" "$SPLIT_SEED" "$AUGMENTATION_SEED" <<'PY'
import hashlib
import json
import pathlib
import subprocess
import sys

target, manifest, work_dir = map(pathlib.Path, sys.argv[1:4])
phase, learning_rate, seed, split_seed, augmentation_seed = sys.argv[4:]
files = {
    name: hashlib.sha256((work_dir / name).read_bytes()).hexdigest()
    for name in (
        "manifests/train_augmented.jsonl",
        "manifests/dev.jsonl",
        "text_vocabulary.json",
        "data_audit.json",
    )
}
identity = {
    "git_revision": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    "immutable_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    "phase": phase,
    "learning_rate": learning_rate,
    "seed": int(seed),
    "split_seed": int(split_seed),
    "augmentation_seed": int(augmentation_seed),
    "prepared_artifact_sha256": files,
}
target.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
PY
}

validate_resume_checkpoint() {
  local checkpoint="$1" artifact_dir="$2" identity="$3"
  [[ -f "$checkpoint" ]] || die "resume checkpoint is missing: $checkpoint"
  case "$(realpath -m "$checkpoint")" in
    "$(realpath -m "$artifact_dir")"/*) ;;
    *) die "resume checkpoint is outside controlled run directory" ;;
  esac
  [[ "$(realpath -m "$checkpoint")" == \
      "$(realpath -m "$artifact_dir/grounding_head_last.pth")" ]] ||
    die "resume checkpoint must be the controlled last checkpoint"
  "$PYTHON_BIN" - "$checkpoint" "$identity" <<'PY'
import json
import pathlib
import sys
import torch

checkpoint = pathlib.Path(sys.argv[1])
expected = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
if payload.get("run_identity") != expected:
    raise SystemExit("resume checkpoint run identity mismatch")
for required in (
    "state_dict", "optimizer_state_dict", "scheduler_state_dict",
    "scaler_state_dict", "epoch", "python_random_state", "torch_random_state",
):
    if required not in payload:
        raise SystemExit(f"resume checkpoint lacks required state: {required}")
PY
}

prepare() {
  assert_source_identity
  local evidence_dir="$OUTPUT_ROOT/evidence/prepare"
  [[ ! -e "$WORK_DIR" ]] ||
    die "shared work already exists; use a new OUTPUT_ROOT to avoid mixed evidence"
  [[ ! -e "$evidence_dir" ]] ||
    die "prepare evidence already exists; use a new OUTPUT_ROOT"
  CURRENT_EVIDENCE_DIR="$evidence_dir"
  CURRENT_ARTIFACT_DIR="$WORK_DIR"
  capture_common_evidence "$evidence_dir"
  mkdir -p "$WORK_DIR"
  local command=(
    "$PYTHON_BIN" -m modules.visual_grounding.scripts.train
    --data-root "$DATA_ROOT" --output-dir "$WORK_DIR"
    --batch-size 32 --num-workers 8
    --split-seed "$SPLIT_SEED" --augmentation-seed "$AUGMENTATION_SEED"
    --prepare-only --rebuild-manifests
  )
  printf '%q ' "${command[@]}" >"$evidence_dir/command.txt"
  start_monitor "$evidence_dir/resource_samples.csv"
  "${command[@]}" 2>&1 | tee "$evidence_dir/prepare.log"
  stop_monitor
  cp "$WORK_DIR/data_audit.json" "$evidence_dir/data_audit.json"
  sha256sum "$WORK_DIR"/manifests/*.jsonl "$WORK_DIR/text_vocabulary.json" \
    "$WORK_DIR/data_audit.json" >"$evidence_dir/prepared_artifact_sha256.txt"
  record_attempt_status 0
  CURRENT_EVIDENCE_DIR=""
  CURRENT_ARTIFACT_DIR=""
}

train_run() {
  local phase="$1" lr="$2" seed="$3" resume_checkpoint="${4:-}"
  assert_source_identity
  require_allowed_lr "$lr"
  [[ -d "$WORK_DIR/feature_cache" ]] ||
    die "shared cache missing; run prepare first"
  [[ -f "$WORK_DIR/data_audit.json" ]] ||
    die "prepared data audit missing; run prepare with the current protocol"
  local run_dir="$OUTPUT_ROOT/runs/$phase/lr_$lr/seed_$seed"
  local artifact_dir="$run_dir/artifacts"
  local identity="$run_dir/run_identity.json"
  if [[ -n "$resume_checkpoint" ]]; then
    [[ -f "$identity" ]] || die "controlled run identity is missing"
    validate_resume_checkpoint "$resume_checkpoint" "$artifact_dir" "$identity"
  else
    [[ ! -e "$run_dir" ]] ||
      die "controlled run already exists; use --resume with its last checkpoint"
    mkdir -p "$artifact_dir"
    create_run_identity "$identity" "$phase" "$lr" "$seed"
  fi
  local evidence_dir
  evidence_dir="$(next_attempt_dir "$run_dir" attempts)"
  CURRENT_EVIDENCE_DIR="$evidence_dir"
  CURRENT_ARTIFACT_DIR="$artifact_dir"
  capture_common_evidence "$evidence_dir"
  cp "$identity" "$evidence_dir/run_identity.json"
  local command=(
    "$PYTHON_BIN" -m modules.visual_grounding.scripts.train
    --data-root "$DATA_ROOT" --output-dir "$WORK_DIR"
    --training-output-dir "$artifact_dir"
    --batch-size 32 --num-workers 8 --seed "$seed"
    --split-seed "$SPLIT_SEED" --augmentation-seed "$AUGMENTATION_SEED"
    --learning-rate "$lr" --skip-cache-build
    --run-identity-file "$identity"
  )
  if [[ -n "$resume_checkpoint" ]]; then
    command+=(--resume "$resume_checkpoint")
  fi
  printf '%q ' "${command[@]}" >"$evidence_dir/command.txt"
  start_monitor "$evidence_dir/resource_samples_train.csv"
  "${command[@]}" 2>&1 | tee "$evidence_dir/train.log"
  stop_monitor
  sha256sum "$artifact_dir"/*.pth >"$evidence_dir/checkpoint_sha256.txt"
  cp "$WORK_DIR/data_audit.json" "$evidence_dir/data_audit.json"
  if [[ ! -d "$run_dir/manifests_snapshot" ]]; then
    cp -r "$WORK_DIR/manifests" "$run_dir/manifests_snapshot"
    cp "$WORK_DIR/text_vocabulary.json" "$run_dir/text_vocabulary.json"
  fi
  record_attempt_status 0
  CURRENT_EVIDENCE_DIR=""
  CURRENT_ARTIFACT_DIR=""
}

require_final_selection() {
  [[ -n "$APPROVAL_ROOT" ]] || die "APPROVAL_ROOT is required after screening"
  [[ -d "$APPROVAL_ROOT" ]] || die "approval root is missing: $APPROVAL_ROOT"
  [[ ! -w "$APPROVAL_ROOT" ]] || die "APPROVAL_ROOT must be read-only"
  local selection="$APPROVAL_ROOT/final_selection.json"
  [[ -f "$selection" ]] || die "human-approved final_selection.json is required"
  "$PYTHON_BIN" - "$selection" "$MANIFEST" "$OUTPUT_ROOT" <<'PY'
import hashlib
import json
import pathlib
import sys

selection_path = pathlib.Path(sys.argv[1])
manifest_path = pathlib.Path(sys.argv[2])
output_root = pathlib.Path(sys.argv[3]).resolve()
selection = json.loads(selection_path.read_text(encoding="utf-8"))
digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
if selection.get("immutable_manifest_sha256") != digest:
    raise SystemExit("final selection manifest SHA mismatch")
if selection.get("selected_learning_rate") not in {"5e-5", "1e-4", "2e-4"}:
    raise SystemExit("final selection learning rate is not approved")
if not selection.get("approved_by") or not selection.get("approved_at_utc"):
    raise SystemExit("final selection lacks human approver or timestamp")
evidence_paths = selection.get("evidence_paths")
if not isinstance(evidence_paths, list) or not evidence_paths:
    raise SystemExit("final selection lacks evidence_paths")
for raw_path in evidence_paths:
    path = (output_root / str(raw_path)).resolve()
    if output_root not in path.parents or not path.exists():
        raise SystemExit(f"selection evidence path is invalid: {raw_path}")
print(selection["selected_learning_rate"])
PY
}

replicate() {
  local seed="$1" resume_checkpoint="${2:-}"
  require_replica_seed "$seed"
  local lr
  lr="$(require_final_selection)"
  train_run replicate "$lr" "$seed" "$resume_checkpoint"
}

evaluate() {
  local phase="$1" lr="$2" seed="$3"
  assert_source_identity
  [[ "$phase" == "screen" || "$phase" == "replicate" ]] ||
    die "evaluation phase must be screen or replicate"
  require_allowed_lr "$lr"
  local selected_lr
  selected_lr="$(require_final_selection)"
  [[ "$lr" == "$selected_lr" ]] ||
    die "full val is only allowed for the human-approved learning rate"
  local run_dir="$OUTPUT_ROOT/runs/$phase/lr_$lr/seed_$seed"
  local checkpoint="$run_dir/artifacts/grounding_head.pth"
  [[ -f "$checkpoint" ]] || die "checkpoint missing: $checkpoint"
  local evidence_dir
  evidence_dir="$(next_attempt_dir "$run_dir" evaluation_attempts)"
  CURRENT_EVIDENCE_DIR="$evidence_dir"
  CURRENT_ARTIFACT_DIR="$run_dir/artifacts"
  capture_common_evidence "$evidence_dir"
  mkdir -p "$EVAL_WORK_DIR"
  local output_json="$evidence_dir/full_val_metrics.json"
  local command=(
    "$PYTHON_BIN" -m modules.visual_grounding.scripts.evaluate
    --data-root "$DATA_ROOT" --output-dir "$EVAL_WORK_DIR"
    --checkpoint "$checkpoint" --batch-size 16 --num-workers 8
    --failure-limit 200 --output-json "$output_json"
  )
  printf '%q ' "${command[@]}" >"$evidence_dir/command.txt"
  start_monitor "$evidence_dir/resource_samples_eval.csv"
  "${command[@]}" 2>&1 | tee "$evidence_dir/evaluate.log"
  stop_monitor
  cp "$output_json" "$run_dir/full_val_metrics.json"
  sha256sum "$checkpoint" "$output_json" >"$evidence_dir/evaluation_sha256.txt"
  record_attempt_status 0
  CURRENT_EVIDENCE_DIR=""
  CURRENT_ARTIFACT_DIR=""
}

parse_resume_option() {
  RESUME_CHECKPOINT=""
  [[ $# -eq 0 ]] && return 0
  [[ $# -eq 2 && "$1" == "--resume" ]] ||
    die "optional recovery syntax is --resume <checkpoint>"
  RESUME_CHECKPOINT="$2"
}

usage() {
  cat <<'EOF'
Usage:
  run_round2.sh prepare
  run_round2.sh screen <5e-5|1e-4|2e-4> [--resume <checkpoint>]
  run_round2.sh replicate <3407|20260710> [--resume <checkpoint>]
  run_round2.sh evaluate <screen|replicate> <5e-5|1e-4|2e-4> <seed>
EOF
}

[[ $# -ge 1 ]] || { usage; exit 2; }
case "$1" in
  prepare)
    [[ $# -eq 1 ]] || die "prepare takes no extra arguments"
    prepare
    ;;
  screen)
    [[ $# -eq 2 || $# -eq 4 ]] ||
      die "screen requires a learning rate and optional recovery checkpoint"
    parse_resume_option "${@:3}"
    train_run screen "$2" "$SCREEN_SEED" "$RESUME_CHECKPOINT"
    ;;
  replicate)
    [[ $# -eq 2 || $# -eq 4 ]] ||
      die "replicate requires a seed and optional recovery checkpoint"
    parse_resume_option "${@:3}"
    replicate "$2" "$RESUME_CHECKPOINT"
    ;;
  evaluate)
    [[ $# -eq 4 ]] ||
      die "evaluate requires phase, learning rate, and seed"
    evaluate "$2" "$3" "$4"
    ;;
  *) usage; exit 2 ;;
esac
