#!/usr/bin/env bash
# Controlled object-counting round-two execution wrapper for Linux RTX 4090.
set -euo pipefail

ROOT="${STARVISION_ROOT:-$(git rev-parse --show-toplevel)}"
PYTHON_BIN="${PYTHON_BIN:?Set PYTHON_BIN to the approved Python executable}"
DATA_ROOT="${DATA_ROOT:-$ROOT/datasets/VRSBench}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/modules/object_counting/outputs/round2/run_001}"
APPROVAL_ROOT="${APPROVAL_ROOT:-}"
PACKAGE_DIR="$ROOT/docs/training-execution/object-counting-round2"
MANIFEST="$PACKAGE_DIR/immutable-manifest.json"

REQUIRED_ANCESTOR="474f2ada8d04436f91cee9522b73908e039f59e5"
REQUIRED_OC_TREE="86a980fde98e2ca6ab589bd659cefef94ab147eb"
REQUIRED_BASE_MODULE="46caea84c873ccbbe3f24fac9082d7974c178bb4"
REQUIRED_GLOBAL_CONFIG="d7ec0caa093938db0e1dd9391be8cebc9d13c38d"
REQUIRED_OC_CONFIG="dbaca10de715daa4c420248c3a7f29bcaebe3a75"
REQUIRED_SUPERVISED_CONFIG="49f37dc96726bf012453f05a5e19f8344b7720a2"
REQUIRED_DISTILL_CONFIG="ca4cb1d6a47a4b56cdf925c443209b34290debfa"
REQUIRED_SEARCH_CONFIG="9e743a6a6a2a71cbcff9f23e3ab982aa489992dc"

SPLIT_SEED=42
AUGMENTATION_SEED=42
FINAL_SEED=42
REPLICA_SEEDS=(17 73)
LRS=(0.0003 0.001 0.003)
WIDTHS=(24 32)
COUNT_WEIGHTS=(0.1 0.2 0.5)
BATCH_SIZES=(16 32)
DISTILL_WEIGHTS=(0.1 0.25 0.5)
NUM_WORKERS=8
EPOCHS=120
NEGATIVE_CLASSES=3
MONITOR_PID=""
CURRENT_RUN_DIR=""

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

die() { echo "[object-counting-round2] ERROR: $*" >&2; exit 2; }

record_failure_evidence() {
  local status=$?
  stop_monitor
  if [[ "$status" -ne 0 && -n "$CURRENT_RUN_DIR" ]]; then
    mkdir -p "$CURRENT_RUN_DIR"
    git -C "$ROOT" status --porcelain >"$CURRENT_RUN_DIR/git_status_failure.txt" || true
    find "$CURRENT_RUN_DIR" -maxdepth 1 -name '*.pth' -type f -print0 | xargs -0r sha256sum >"$CURRENT_RUN_DIR/checkpoint_sha256_failure.txt" || true
    printf '%s\n' "$status" >"$CURRENT_RUN_DIR/exit_status.txt"
  fi
  trap - EXIT
  exit "$status"
}

trap record_failure_evidence EXIT

contains() {
  local needle="$1"; shift
  local value
  for value in "$@"; do [[ "$needle" == "$value" ]] && return 0; done
  return 1
}

require_replica_seed() {
  contains "$1" "${REPLICA_SEEDS[@]}" || die "seed '$1' is not an approved replica seed"
}

assert_source_identity() {
  [[ -f "$MANIFEST" ]] || die "immutable manifest missing: $MANIFEST"
  (cd "$PACKAGE_DIR" && sha256sum -c SHA256SUMS) >/dev/null || die "execution package checksum failed"
  case "$(realpath -m "$OUTPUT_ROOT")" in
    "$(realpath -m "$ROOT/modules/object_counting/outputs/round2")"/*) ;;
    *) die "OUTPUT_ROOT must remain below modules/object_counting/outputs/round2" ;;
  esac
  [[ "$(git -C "$ROOT" branch --show-current)" == "main" ]] || die "branch must be main"
  git -C "$ROOT" merge-base --is-ancestor "$REQUIRED_ANCESTOR" HEAD || die "PR #21 baseline is not an ancestor of HEAD"
  [[ "$(git -C "$ROOT" rev-parse HEAD:modules/object_counting)" == "$REQUIRED_OC_TREE" ]] || die "object_counting source tree differs from locked baseline"
  [[ "$(git -C "$ROOT" rev-parse HEAD:modules/base_module.py)" == "$REQUIRED_BASE_MODULE" ]] || die "BaseModule differs from locked baseline"
  [[ "$(git -C "$ROOT" rev-parse HEAD:configs/default.yaml)" == "$REQUIRED_GLOBAL_CONFIG" ]] || die "global config differs from locked baseline"
  [[ "$(git -C "$ROOT" rev-parse HEAD:modules/object_counting/configs/default.yaml)" == "$REQUIRED_OC_CONFIG" ]] || die "object-counting default config differs"
  [[ "$(git -C "$ROOT" rev-parse HEAD:modules/object_counting/configs/round2_supervised.yaml)" == "$REQUIRED_SUPERVISED_CONFIG" ]] || die "supervised round-two config differs"
  [[ "$(git -C "$ROOT" rev-parse HEAD:modules/object_counting/configs/round2_distillation.yaml)" == "$REQUIRED_DISTILL_CONFIG" ]] || die "distillation round-two config differs"
  [[ "$(git -C "$ROOT" rev-parse HEAD:modules/object_counting/configs/round2_search_space.yaml)" == "$REQUIRED_SEARCH_CONFIG" ]] || die "search-space config differs"
  git -C "$ROOT" diff --exit-code >/dev/null || die "tracked source has unstaged changes"
  [[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=normal)" ]] || die "worktree is not clean"
  [[ -x "$PYTHON_BIN" ]] || die "PYTHON_BIN is not executable"
  [[ -d "$DATA_ROOT/Annotations_train" && -d "$DATA_ROOT/Annotations_val" ]] || die "VRSBench annotations are missing"
  command -v nvidia-smi >/dev/null || die "nvidia-smi is required"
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

capture_evidence() {
  local run_dir="$1"
  mkdir -p "$run_dir"
  git -C "$ROOT" rev-parse HEAD >"$run_dir/git_revision.txt"
  git -C "$ROOT" status --porcelain >"$run_dir/git_status_preflight.txt"
  sha256sum "$MANIFEST" >"$run_dir/immutable_manifest.sha256"
  cp "$ROOT/modules/object_counting/configs/round2_supervised.yaml" "$run_dir/round2_supervised_snapshot.yaml"
  cp "$ROOT/modules/object_counting/configs/round2_distillation.yaml" "$run_dir/round2_distillation_snapshot.yaml"
  cp "$MANIFEST" "$run_dir/immutable_manifest_snapshot.json"
  "$PYTHON_BIN" --version >"$run_dir/python_version.txt"
  nvidia-smi >"$run_dir/nvidia_smi_preflight.txt"
  df -h "$OUTPUT_ROOT" >"$run_dir/disk_preflight.txt"
}

postflight() {
  local run_dir="$1"
  git -C "$ROOT" status --porcelain >"$run_dir/git_status_postflight.txt"
  find "$run_dir" -maxdepth 1 -name '*.pth' -type f -print0 | xargs -0r sha256sum >"$run_dir/checkpoint_sha256.txt"
}

require_prepared() {
  local evidence="$OUTPUT_ROOT/evidence/prepare"
  [[ -f "$evidence/prepare_data.log" && -f "$evidence/train_dry_run.log" && -f "$evidence/evaluate_dry_run.log" ]] || die "prepare must complete before screening"
}

selection_value() {
  local selection_name="$1" field="$2"
  [[ -n "$APPROVAL_ROOT" && -d "$APPROVAL_ROOT" ]] || die "APPROVAL_ROOT must point to the human-controlled selection directory"
  [[ ! -w "$APPROVAL_ROOT" ]] || die "APPROVAL_ROOT must be read-only to the training agent"
  "$PYTHON_BIN" - "$APPROVAL_ROOT/${selection_name}.json" "$MANIFEST" "$selection_name" "$field" <<'PY'
import hashlib
import json
import pathlib
import sys

selection_path, manifest_path, expected_type, field = map(pathlib.Path, sys.argv[1:])
payload = json.loads(selection_path.read_text(encoding="utf-8"))
digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
if payload.get("selection_type") != str(expected_type):
    raise SystemExit("selection_type mismatch")
if payload.get("immutable_manifest_sha256") != digest:
    raise SystemExit("immutable manifest SHA mismatch")
if not payload.get("approved_by"):
    raise SystemExit("selection lacks approved_by")
if not payload.get("approved_at_utc"):
    raise SystemExit("selection lacks approved_at_utc")
if not isinstance(payload.get("evidence_paths"), list) or not payload["evidence_paths"]:
    raise SystemExit("selection lacks human-reviewed evidence_paths")
selected = payload.get("selected")
if not isinstance(selected, dict) or str(field) not in selected:
    raise SystemExit(f"selection lacks selected.{field}")
print(selected[str(field)])
PY
}

require_value() {
  local value="$1" description="$2"; shift 2
  contains "$value" "$@" || die "$description '$value' is outside the immutable matrix"
}

supervised_params() {
  SUP_LR="$(selection_value selection_supervised_lr learning_rate)"
  SUP_WIDTH="$(selection_value selection_supervised_width model_width)"
  SUP_COUNT="$(selection_value selection_supervised_count count_loss_weight)"
  SUP_BATCH="$(selection_value selection_supervised_batch batch_size)"
  require_value "$SUP_LR" "learning rate" "${LRS[@]}"
  require_value "$SUP_WIDTH" "model width" "${WIDTHS[@]}"
  require_value "$SUP_COUNT" "count loss weight" "${COUNT_WEIGHTS[@]}"
  require_value "$SUP_BATCH" "batch size" "${BATCH_SIZES[@]}"
}

supervised_core_params() {
  SUP_LR="$(selection_value selection_supervised_lr learning_rate)"
  SUP_WIDTH="$(selection_value selection_supervised_width model_width)"
  SUP_COUNT="$(selection_value selection_supervised_count count_loss_weight)"
  require_value "$SUP_LR" "learning rate" "${LRS[@]}"
  require_value "$SUP_WIDTH" "model width" "${WIDTHS[@]}"
  require_value "$SUP_COUNT" "count loss weight" "${COUNT_WEIGHTS[@]}"
}

require_teacher_audit() {
  local audit="$OUTPUT_ROOT/teacher_audit/teacher_audit.json"
  [[ -n "${TEACHER_MANIFEST:-}" && -n "${TEACHER_METADATA:-}" ]] || die "TEACHER_MANIFEST and TEACHER_METADATA must be set"
  [[ -f "$TEACHER_MANIFEST" && -f "$TEACHER_METADATA" ]] || die "approved teacher inputs are missing"
  [[ -f "$audit" ]] || die "teacher audit is missing; run teacher-audit first"
  [[ -f "$OUTPUT_ROOT/teacher_audit/teacher_input_sha256.txt" ]] || die "teacher input hash evidence is missing"
  sha256sum -c "$OUTPUT_ROOT/teacher_audit/teacher_input_sha256.txt" >/dev/null || die "teacher manifest or metadata changed after audit"
  "$PYTHON_BIN" - "$audit" "$TEACHER_MANIFEST" <<'PY'
import hashlib
import json
import pathlib
import sys

audit = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
manifest_digest = hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest()
gate = audit.get("gate", {})
required = ("passed", "teacher_better_than_student", "resource_evidence_complete")
if not all(gate.get(key) is True for key in required):
    raise SystemExit("teacher audit gate did not pass")
if audit.get("teacher_manifest_sha256") != manifest_digest:
    raise SystemExit("teacher audit does not match TEACHER_MANIFEST")
PY
}

run_train() {
  local recipe="$1" phase="$2" candidate="$3" seed="$4" lr="$5" width="$6" count_weight="$7" batch="$8"
  local run_dir="$OUTPUT_ROOT/runs/${recipe}_${phase}/candidate_${candidate}/seed_${seed}"
  [[ ! -e "$run_dir" ]] || die "run directory already exists: $run_dir"
  assert_source_identity
  CURRENT_RUN_DIR="$run_dir"
  capture_evidence "$run_dir"
  local config="$ROOT/modules/object_counting/configs/round2_supervised.yaml"
  local extra=()
  if [[ "$recipe" == "distill" ]]; then
    require_teacher_audit
    config="$ROOT/modules/object_counting/configs/round2_distillation.yaml"
    extra=(--teacher-pseudo-manifest "$TEACHER_MANIFEST" --teacher-audit-json "$OUTPUT_ROOT/teacher_audit/teacher_audit.json" --distill-weight "$candidate")
  fi
  printf '%q ' "$PYTHON_BIN" -m modules.object_counting.scripts.train --config "$config" --mode "$([[ "$recipe" == distill ]] && echo distillation || echo supervised)" --data-root "$DATA_ROOT" --output-dir "$run_dir" --epochs "$EPOCHS" --batch-size "$batch" --num-workers "$NUM_WORKERS" --learning-rate "$lr" --model-width "$width" --count-loss-weight "$count_weight" --seed "$seed" --split-seed "$SPLIT_SEED" --augmentation-seed "$AUGMENTATION_SEED" --precision bf16 --device cuda:0 "${extra[@]}" >"$run_dir/command.txt"
  start_monitor "$run_dir/resource_samples_train.csv"
  "$PYTHON_BIN" -m modules.object_counting.scripts.train \
    --config "$config" --mode "$([[ "$recipe" == distill ]] && echo distillation || echo supervised)" \
    --data-root "$DATA_ROOT" --output-dir "$run_dir" --epochs "$EPOCHS" \
    --batch-size "$batch" --num-workers "$NUM_WORKERS" --learning-rate "$lr" \
    --model-width "$width" --count-loss-weight "$count_weight" \
    --seed "$seed" --split-seed "$SPLIT_SEED" --augmentation-seed "$AUGMENTATION_SEED" \
    --precision bf16 --device cuda:0 "${extra[@]}" 2>&1 | tee "$run_dir/train.log"
  stop_monitor
  postflight "$run_dir"
}

prepare() {
  assert_source_identity
  local run_dir="$OUTPUT_ROOT/evidence/prepare"
  [[ ! -e "$run_dir" ]] || die "prepare evidence already exists; choose a new OUTPUT_ROOT"
  CURRENT_RUN_DIR="$run_dir"
  capture_evidence "$run_dir"
  start_monitor "$run_dir/resource_samples.csv"
  "$PYTHON_BIN" -m modules.object_counting.scripts.prepare_data \
    --data-root "$DATA_ROOT" --output-dir "$OUTPUT_ROOT/prepared" --split all --rebuild \
    2>&1 | tee "$run_dir/prepare_data.log"
  "$PYTHON_BIN" -m modules.object_counting.scripts.train \
    --config "$ROOT/modules/object_counting/configs/round2_supervised.yaml" \
    --mode supervised --dry-run 2>&1 | tee "$run_dir/train_dry_run.log"
  "$PYTHON_BIN" -m modules.object_counting.scripts.evaluate \
    --dry-run 2>&1 | tee "$run_dir/evaluate_dry_run.log"
  stop_monitor
  postflight "$run_dir"
}

screen() {
  local kind="$1" value="$2"
  require_prepared
  case "$kind" in
    supervised-lr)
      require_value "$value" "learning rate" "${LRS[@]}"
      run_train supervised screen_lr "$value" "$FINAL_SEED" "$value" 24 0.2 32 ;;
    supervised-width)
      require_value "$value" "model width" "${WIDTHS[@]}"
      local lr; lr="$(selection_value selection_supervised_lr learning_rate)"
      require_value "$lr" "learning rate" "${LRS[@]}"
      run_train supervised screen_width "$value" "$FINAL_SEED" "$lr" "$value" 0.2 32 ;;
    supervised-count)
      require_value "$value" "count loss weight" "${COUNT_WEIGHTS[@]}"
      local lr width
      lr="$(selection_value selection_supervised_lr learning_rate)"
      width="$(selection_value selection_supervised_width model_width)"
      require_value "$lr" "learning rate" "${LRS[@]}"; require_value "$width" "model width" "${WIDTHS[@]}"
      run_train supervised screen_count "$value" "$FINAL_SEED" "$lr" "$width" "$value" 32 ;;
    supervised-batch)
      require_value "$value" "batch size" "${BATCH_SIZES[@]}"
      supervised_core_params
      run_train supervised screen_batch "$value" "$FINAL_SEED" "$SUP_LR" "$SUP_WIDTH" "$SUP_COUNT" "$value" ;;
    distill)
      require_value "$value" "distill weight" "${DISTILL_WEIGHTS[@]}"
      supervised_params; require_supervised_frozen; require_teacher_audit
      run_train distill screen_distill "$value" "$FINAL_SEED" "$SUP_LR" "$SUP_WIDTH" "$SUP_COUNT" "$SUP_BATCH" ;;
    *) die "unknown screen kind: $kind" ;;
  esac
}

finalize() {
  local recipe="$1"
  require_prepared
  supervised_params
  if [[ "$recipe" == "supervised" ]]; then
    run_train supervised final final "$FINAL_SEED" "$SUP_LR" "$SUP_WIDTH" "$SUP_COUNT" "$SUP_BATCH"
  elif [[ "$recipe" == "distill" ]]; then
    local weight; weight="$(selection_value selection_distillation distill_weight)"
    require_value "$weight" "distill weight" "${DISTILL_WEIGHTS[@]}"
    require_teacher_audit
    run_train distill final "$weight" "$FINAL_SEED" "$SUP_LR" "$SUP_WIDTH" "$SUP_COUNT" "$SUP_BATCH"
  else die "recipe must be supervised or distill"; fi
}

replicate() {
  local recipe="$1" seed="$2"
  require_replica_seed "$seed"; supervised_params
  require_finalized "$recipe"
  if [[ "$recipe" == "supervised" ]]; then
    run_train supervised replicate final "$seed" "$SUP_LR" "$SUP_WIDTH" "$SUP_COUNT" "$SUP_BATCH"
  elif [[ "$recipe" == "distill" ]]; then
    local weight; weight="$(selection_value selection_distillation distill_weight)"
    require_value "$weight" "distill weight" "${DISTILL_WEIGHTS[@]}"; require_teacher_audit
    run_train distill replicate "$weight" "$seed" "$SUP_LR" "$SUP_WIDTH" "$SUP_COUNT" "$SUP_BATCH"
  else die "recipe must be supervised or distill"; fi
}

recipe_run_dir() {
  local recipe="$1" seed="$2"
  if [[ "$recipe" == "supervised" ]]; then
    printf '%s\n' "$OUTPUT_ROOT/runs/supervised_final/candidate_final/seed_$seed"
  else
    local weight; weight="$(selection_value selection_distillation distill_weight)"
    printf '%s\n' "$OUTPUT_ROOT/runs/distill_final/candidate_$weight/seed_$seed"
  fi
}

require_finalized() {
  local recipe="$1"
  local final_dir; final_dir="$(recipe_run_dir "$recipe" "$FINAL_SEED")"
  [[ -f "$final_dir/object_detector_best.pth" ]] || die "finalize $recipe must complete before replication or evaluation"
}

require_three_full_vals() {
  local recipe="$1" seed run_dir
  for seed in "$FINAL_SEED" "${REPLICA_SEEDS[@]}"; do
    run_dir="$(recipe_run_dir "$recipe" "$seed")"
    [[ -f "$run_dir/object_detector_best.pth" ]] || die "missing $recipe checkpoint for seed $seed"
    [[ -f "$run_dir/full_val_metrics.json" ]] || die "missing $recipe full val for seed $seed"
  done
}

require_three_checkpoints() {
  local recipe="$1" seed run_dir
  for seed in "$FINAL_SEED" "${REPLICA_SEEDS[@]}"; do
    run_dir="$(recipe_run_dir "$recipe" "$seed")"
    [[ -f "$run_dir/object_detector_best.pth" ]] || die "three-seed training is incomplete for $recipe; missing seed $seed"
  done
}

require_supervised_frozen() {
  require_three_checkpoints supervised
  local final_dir; final_dir="$(recipe_run_dir supervised "$FINAL_SEED")"
  [[ -f "$final_dir/dev_threshold_calibration.json" ]] || die "supervised dev calibration must complete before teacher audit or distillation"
}

calibrate() {
  [[ "$1" == "supervised" ]] || die "only supervised calibration is approved"
  supervised_params
  local run_dir; run_dir="$(recipe_run_dir supervised "$FINAL_SEED")"
  [[ -f "$run_dir/object_detector_best.pth" ]] || die "supervised final checkpoint missing"
  [[ -f "$run_dir/manifests/round2_dev_seed42.jsonl" ]] || die "fixed dev manifest missing"
  assert_source_identity; CURRENT_RUN_DIR="$run_dir"; capture_evidence "$run_dir/evidence/calibrate"
  start_monitor "$run_dir/resource_samples_calibrate.csv"
  "$PYTHON_BIN" -m modules.object_counting.scripts.evaluate \
    --checkpoint "$run_dir/object_detector_best.pth" --data-root "$DATA_ROOT" \
    --manifest "$run_dir/manifests/round2_dev_seed42.jsonl" --batch-size "$SUP_BATCH" \
    --num-workers "$NUM_WORKERS" --precision bf16 --device cuda:0 \
    --negative-classes-per-image "$NEGATIVE_CLASSES" --calibrate-thresholds \
    --output-json "$run_dir/dev_threshold_calibration.json" 2>&1 | tee "$run_dir/calibrate.log"
  stop_monitor
  postflight "$run_dir"
}

teacher_audit() {
  supervised_params
  [[ -n "${TEACHER_MANIFEST:-}" && -n "${TEACHER_METADATA:-}" ]] || die "TEACHER_MANIFEST and TEACHER_METADATA must be set"
  [[ -f "$TEACHER_MANIFEST" && -f "$TEACHER_METADATA" ]] || die "approved teacher inputs are missing"
  local student_dir; student_dir="$(recipe_run_dir supervised "$FINAL_SEED")"
  local hard_manifest="$student_dir/manifests/round2_train_seed42.jsonl"
  [[ -f "$student_dir/object_detector_best.pth" && -f "$hard_manifest" ]] || die "final supervised checkpoint/manifests missing"
  local audit_dir="$OUTPUT_ROOT/teacher_audit"
  [[ ! -e "$audit_dir" ]] || die "teacher audit already exists; use a new OUTPUT_ROOT"
  require_supervised_frozen
  assert_source_identity; CURRENT_RUN_DIR="$audit_dir"; capture_evidence "$audit_dir"
  sha256sum "$TEACHER_MANIFEST" "$TEACHER_METADATA" >"$audit_dir/teacher_input_sha256.txt"
  start_monitor "$audit_dir/resource_samples_teacher_audit.csv"
  "$PYTHON_BIN" -m modules.object_counting.scripts.evaluate \
    --checkpoint "$student_dir/object_detector_best.pth" --data-root "$DATA_ROOT" \
    --manifest "$hard_manifest" --batch-size "$SUP_BATCH" --num-workers "$NUM_WORKERS" \
    --precision bf16 --device cuda:0 --output-json "$audit_dir/student_metrics.json" \
    2>&1 | tee "$audit_dir/student_evaluate.log"
  "$PYTHON_BIN" -m modules.object_counting.scripts.audit_teacher \
    --hard-manifest "$hard_manifest" --teacher-manifest "$TEACHER_MANIFEST" \
    --student-metrics-json "$audit_dir/student_metrics.json" --teacher-metadata-json "$TEACHER_METADATA" \
    --output-json "$audit_dir/teacher_audit.json" 2>&1 | tee "$audit_dir/audit.log"
  stop_monitor
  postflight "$audit_dir"
}

evaluate() {
  local recipe="$1" seed="$2"
  [[ "$recipe" == "supervised" || "$recipe" == "distill" ]] || die "recipe must be supervised or distill"
  [[ "$seed" == "$FINAL_SEED" ]] || require_replica_seed "$seed"
  supervised_params
  if [[ "$recipe" == "distill" ]]; then selection_value selection_distillation distill_weight >/dev/null; fi
  require_finalized "$recipe"
  require_three_checkpoints "$recipe"
  local run_dir; run_dir="$(recipe_run_dir "$recipe" "$seed")"
  [[ -f "$run_dir/object_detector_best.pth" ]] || die "checkpoint missing: $run_dir/object_detector_best.pth"
  assert_source_identity; CURRENT_RUN_DIR="$run_dir"; capture_evidence "$run_dir/evidence/evaluate"
  start_monitor "$run_dir/resource_samples_eval.csv"
  "$PYTHON_BIN" -m modules.object_counting.scripts.evaluate \
    --checkpoint "$run_dir/object_detector_best.pth" --data-root "$DATA_ROOT" --split val \
    --output-dir "$run_dir/evaluation_work" --batch-size "$SUP_BATCH" --num-workers "$NUM_WORKERS" \
    --precision bf16 --device cuda:0 --negative-classes-per-image "$NEGATIVE_CLASSES" \
    --output-json "$run_dir/full_val_metrics.json" 2>&1 | tee "$run_dir/evaluate.log"
  stop_monitor; postflight "$run_dir"
}

mme() {
  local recipe seed
  recipe="$(selection_value selection_deployment recipe)"; seed="$(selection_value selection_deployment seed)"
  [[ "$recipe" == "supervised" || "$recipe" == "distill" ]] || die "deployment recipe is invalid"
  [[ "$seed" == "$FINAL_SEED" ]] || require_replica_seed "$seed"
  [[ -n "${MME_ROOT:-}" && -d "$MME_ROOT" ]] || die "MME_ROOT must reference the approved MME-Real-RS directory"
  require_three_full_vals "$recipe"
  local run_dir; run_dir="$(recipe_run_dir "$recipe" "$seed")"
  assert_source_identity; CURRENT_RUN_DIR="$run_dir"; capture_evidence "$run_dir/evidence/mme"
  start_monitor "$run_dir/resource_samples_mme.csv"
  "$PYTHON_BIN" -m modules.object_counting.scripts.evaluate_mme \
    --dataset-root "$MME_ROOT" --checkpoint "$run_dir/object_detector_best.pth" \
    --precision bf16 --device cuda:0 --output-json "$run_dir/mme_stress.json" \
    2>&1 | tee "$run_dir/mme.log"
  stop_monitor
  postflight "$run_dir"
}

usage() {
  cat <<'EOF'
Usage:
  run_round2.sh prepare
  run_round2.sh screen <supervised-lr|supervised-width|supervised-count|supervised-batch|distill> <approved-value>
  run_round2.sh finalize <supervised|distill>
  run_round2.sh replicate <supervised|distill> <17|73>
  run_round2.sh calibrate supervised
  run_round2.sh teacher-audit
  run_round2.sh evaluate <supervised|distill> <42|17|73>
  run_round2.sh mme
EOF
}

[[ $# -ge 1 ]] || { usage; exit 2; }
case "$1" in
  prepare) [[ $# -eq 1 ]] || die "prepare takes no extra arguments"; prepare ;;
  screen) [[ $# -eq 3 ]] || die "screen requires kind and value"; screen "$2" "$3" ;;
  finalize) [[ $# -eq 2 ]] || die "finalize requires recipe"; finalize "$2" ;;
  replicate) [[ $# -eq 3 ]] || die "replicate requires recipe and seed"; replicate "$2" "$3" ;;
  calibrate) [[ $# -eq 2 ]] || die "calibrate requires recipe"; calibrate "$2" ;;
  teacher-audit) [[ $# -eq 1 ]] || die "teacher-audit takes no extra arguments"; teacher_audit ;;
  evaluate) [[ $# -eq 3 ]] || die "evaluate requires recipe and seed"; evaluate "$2" "$3" ;;
  mme) [[ $# -eq 1 ]] || die "mme takes no extra arguments"; mme ;;
  *) usage; exit 2 ;;
esac
