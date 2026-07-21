#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'
umask 077

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT_INPUT="${STARVISION_ROOT:-$(git -C "$PACKAGE_DIR" rev-parse --show-toplevel)}"
ROOT="$(cd "$ROOT_INPUT" && pwd -P)"
MANIFEST="$PACKAGE_DIR/immutable-manifest.json"
CONTROL_UTILS="$PACKAGE_DIR/control_utils.py"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"
APPROVAL_ROOT="${APPROVAL_ROOT:-}"
DATA_ROOT="${DATA_ROOT:-}"
TEACHER_REPO="${TEACHER_REPO:-}"
TEACHER_CHECKPOINT="${TEACHER_CHECKPOINT:-}"
CURRENT_STAGE="bootstrap"
EVIDENCE_DIR=""
RESUME_CHECKPOINT=""
TARGET_SEED=""
FIXTURE=false
PLATFORM=""
GIT_HEAD_FILE=""

die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

detect_platform() {
  local uname_value kernel_release
  uname_value="$(uname -s)"
  case "$uname_value" in
    Linux)
      kernel_release="$(uname -r)"
      if [[ -n "${WSL_INTEROP:-}" || "$kernel_release" == *[Mm]icrosoft* ]]; then
        printf '%s\n' "WSL2"
      else
        printf '%s\n' "Linux"
      fi
      ;;
    MINGW*|MSYS*|CYGWIN*) printf '%s\n' "Windows Git Bash" ;;
    *) die "unsupported platform from uname -s: $uname_value" ;;
  esac
}

find_nvidia_smi() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    command -v nvidia-smi
  elif [[ "$PLATFORM" == "WSL2" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then
    printf '%s\n' /usr/lib/wsl/lib/nvidia-smi
  else
    return 1
  fi
}

on_error() {
  local code=$?
  trap - ERR INT TERM
  if [[ -n "$EVIDENCE_DIR" && -d "$EVIDENCE_DIR" ]]; then
    "$PYTHON_BIN" "$CONTROL_UTILS" write-text "$EVIDENCE_DIR/exit_code.txt" "$code" || true
    "$PYTHON_BIN" "$CONTROL_UTILS" write-utc "$EVIDENCE_DIR/failed_at_utc.txt" || true
  fi
  printf 'change_detection round2 failed: stage=%s exit=%s\n' "$CURRENT_STAGE" "$code" >&2
  exit "$code"
}
trap on_error ERR INT TERM

verify_package() {
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-checksums "$PACKAGE_DIR/SHA256SUMS"
  "$PYTHON_BIN" -m json.tool "$MANIFEST" >/dev/null
  "$PYTHON_BIN" -m json.tool "$PACKAGE_DIR/final-selection.template.json" >/dev/null
}

require_common() {
  command -v git >/dev/null || die "git is required"
  [[ -x "$PYTHON_BIN" ]] || command -v "$PYTHON_BIN" >/dev/null || die "PYTHON_BIN is not executable"
  [[ -f "$CONTROL_UTILS" ]] || die "control_utils.py is required"
  [[ -n "$OUTPUT_ROOT" ]] || die "OUTPUT_ROOT is required"
  mkdir -p "$OUTPUT_ROOT"
  OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd -P)"
  [[ "$OUTPUT_ROOT" != "$ROOT" && "$OUTPUT_ROOT" != "$ROOT/docs" ]] || die "unsafe OUTPUT_ROOT"
  EVIDENCE_DIR="$OUTPUT_ROOT/evidence/$CURRENT_STAGE"
  GIT_HEAD_FILE="$OUTPUT_ROOT/run-git-head.txt"
  mkdir -p "$EVIDENCE_DIR"
  PLATFORM="$(detect_platform)"
  printf 'round2 platform=%s\n' "$PLATFORM"
  "$PYTHON_BIN" "$CONTROL_UTILS" runtime-info "$OUTPUT_ROOT"
}

verify_git_identity() {
  [[ "$(git -C "$ROOT" branch --show-current)" == "main" ]] || die "training checkout must be on main"
  git -C "$ROOT" merge-base --is-ancestor fa165f77b7dfd0d29994cbebb2871fc4eadeabff HEAD || die "required main baseline is missing"
  [[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=normal)" ]] || die "Git worktree must be clean"
}

bind_git_head() {
  local current
  current="$(git -C "$ROOT" rev-parse HEAD)"
  "$PYTHON_BIN" "$CONTROL_UTILS" bind-git-head \
    "$GIT_HEAD_FILE" "$current" --create >/dev/null
  cp "$GIT_HEAD_FILE" "$EVIDENCE_DIR/git-head.txt"
}

verify_git_head_unchanged() {
  local current
  current="$(git -C "$ROOT" rev-parse HEAD)"
  "$PYTHON_BIN" "$CONTROL_UTILS" bind-git-head \
    "$GIT_HEAD_FILE" "$current" >/dev/null
  cp "$GIT_HEAD_FILE" "$EVIDENCE_DIR/git-head.txt"
}

require_resources() {
  [[ -d "$DATA_ROOT" ]] || die "DATA_ROOT is required and must contain images/{train,val,test}"
  [[ -d "$TEACHER_REPO" ]] || die "TEACHER_REPO is required"
  [[ -f "$TEACHER_CHECKPOINT" ]] || die "TEACHER_CHECKPOINT is required"
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-teacher \
    "$MANIFEST" "$TEACHER_REPO" "$TEACHER_CHECKPOINT" >/dev/null
}

require_approval() {
  local name="$1" path
  local approval_args=()
  [[ -n "$APPROVAL_ROOT" && -d "$APPROVAL_ROOT" ]] || die "APPROVAL_ROOT is required"
  path="$APPROVAL_ROOT/$name"
  [[ -f "$path" ]] || die "missing human approval: $path"
  if [[ "$name" == "teacher-approved.json" ]]; then
    approval_args=(
      --teacher-train-manifest "$OUTPUT_ROOT/teacher/train.jsonl"
      --teacher-val-manifest "$OUTPUT_ROOT/teacher/val.jsonl"
      --teacher-audit "$OUTPUT_ROOT/evidence/teacher-audit/teacher-audit.json"
    )
  fi
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-approval \
    "$path" "$MANIFEST" "${approval_args[@]}" >/dev/null
  cp "$path" "$EVIDENCE_DIR/$name"
  "$PYTHON_BIN" "$CONTROL_UTILS" sha256 "$path" >"$EVIDENCE_DIR/$name.sha256"
}

prepare_split() {
  local split="$1"
  "$PYTHON_BIN" -m modules.change_detection.scripts.train \
    --prepare-only \
    --data-root "$DATA_ROOT/images/$split" \
    --prepared-output "$OUTPUT_ROOT/manifests/$split.jsonl"
}

train_common() {
  local output="$1" seed="$2" epochs="$3"; shift 3
  local resume_args=()
  [[ -z "$RESUME_CHECKPOINT" ]] || resume_args=(--resume-from-checkpoint "$RESUME_CHECKPOINT")
  "$PYTHON_BIN" -m modules.change_detection.scripts.train \
    --train-jsonl "$OUTPUT_ROOT/manifests/train.jsonl" \
    --val-jsonl "$OUTPUT_ROOT/manifests/val.jsonl" \
    --output "$output/model.pth" \
    --best-output "$output/best.pth" \
    --checkpoint-dir "$output/checkpoints" \
    --checkpoint-every-steps 500 \
    --epochs "$epochs" --batch-size 16 --input-size 256,256 \
    --loss-type ce_dice --class-weights 1,4 --dice-weight 0.7 \
    --augment hflip,vflip,rot90 --precision fp16 --device cuda \
    --seed "$seed" "${resume_args[@]}" "$@" | tee "$EVIDENCE_DIR/train.json"
}

stage_preflight() {
  verify_package
  "$PYTHON_BIN" - <<'PY'
import importlib
for name in ("torch", "torchvision", "timm", "einops", "numpy", "PIL"):
    importlib.import_module(name)
print("python dependencies: pass")
PY
  if [[ "$FIXTURE" == true ]]; then
    "$PYTHON_BIN" -m pytest "$ROOT/modules/change_detection/tests" -q -p no:cacheprovider
    return
  fi
  verify_git_identity
  require_resources
  local nvidia_smi_bin
  nvidia_smi_bin="$(find_nvidia_smi)" || die "nvidia-smi not found in PATH or WSL2 fallback"
  "$nvidia_smi_bin" >"$EVIDENCE_DIR/nvidia-smi.txt"
  bind_git_head
}

stage_prepare() {
  local exclusion_args=()
  prepare_split train
  prepare_split val
  prepare_split test
  if [[ "$FIXTURE" != true ]]; then
    exclusion_args=(
      --apply-approved-exclusions "$MANIFEST"
      --exclusions-output "$EVIDENCE_DIR/split-exclusions.json"
    )
  fi
  "$PYTHON_BIN" -m modules.change_detection.scripts.audit_data \
    --train-jsonl "$OUTPUT_ROOT/manifests/train.jsonl" \
    --val-jsonl "$OUTPUT_ROOT/manifests/val.jsonl" \
    --test-jsonl "$OUTPUT_ROOT/manifests/test.jsonl" \
    --output "$EVIDENCE_DIR/data-audit.json" \
    "${exclusion_args[@]}"
}

stage_baseline() { train_common "$OUTPUT_ROOT/baseline/seed-42" 42 200; }

stage_teacher_export() {
  require_resources
  for split in train val; do
    "$PYTHON_BIN" -m modules.change_detection.scripts.export_change_agent_logits \
      --train-jsonl "$OUTPUT_ROOT/manifests/$split.jsonl" \
      --teacher-repo "$TEACHER_REPO" \
      --teacher-checkpoint "$TEACHER_CHECKPOINT" \
      --output-jsonl "$OUTPUT_ROOT/teacher/$split.jsonl" \
      --logits-dir "$OUTPUT_ROOT/teacher/$split" \
      --device cuda | tee "$EVIDENCE_DIR/$split-export.json"
  done
}

stage_teacher_audit() {
  "$PYTHON_BIN" -m modules.change_detection.scripts.audit_teacher \
    --teacher-logits-jsonl "$OUTPUT_ROOT/teacher/val.jsonl" \
    --references "$OUTPUT_ROOT/manifests/val.jsonl" \
    --output "$EVIDENCE_DIR/teacher-audit.json"
}

stage_distill_screen() {
  require_approval teacher-approved.json
  train_common "$OUTPUT_ROOT/distill-screen/seed-42" 42 10 \
    --distill --teacher-logits-jsonl "$OUTPUT_ROOT/teacher/train.jsonl" \
    --alpha 0.3 --temperature 4.0
}

selected_recipe() {
  "$PYTHON_BIN" - "$APPROVAL_ROOT/recipe-selection.json" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
recipe = payload.get("recipe")
if recipe not in {"supervised", "distill"}:
    raise SystemExit("recipe must be supervised or distill")
print(recipe)
PY
}

train_recipe() {
  local destination="$1" seed="$2" recipe="$3"
  if [[ "$recipe" == "distill" ]]; then
    train_common "$destination" "$seed" 200 \
      --distill --teacher-logits-jsonl "$OUTPUT_ROOT/teacher/train.jsonl" \
      --alpha 0.3 --temperature 4.0
  else
    train_common "$destination" "$seed" 200
  fi
}

stage_finalize() {
  require_approval recipe-selection.json
  local recipe
  recipe="$(selected_recipe)"
  train_recipe "$OUTPUT_ROOT/final/$recipe/seed-42" 42 "$recipe"
}

stage_replicate() {
  require_approval recipe-selection.json
  local recipe
  recipe="$(selected_recipe)"
  [[ "$TARGET_SEED" == "17" || "$TARGET_SEED" == "73" ]] || die "replicate requires --seed 17 or --seed 73"
  train_recipe "$OUTPUT_ROOT/final/$recipe/seed-$TARGET_SEED" "$TARGET_SEED" "$recipe"
}

stage_evaluate() {
  require_approval recipe-selection.json
  local recipe seed checkpoint prediction_dir
  recipe="$(selected_recipe)"
  for seed in 42 17 73; do
    checkpoint="$OUTPUT_ROOT/final/$recipe/seed-$seed/best.pth"
    prediction_dir="$OUTPUT_ROOT/evaluation/$recipe/seed-$seed"
    "$PYTHON_BIN" -m modules.change_detection.scripts.predict \
      --input-jsonl "$OUTPUT_ROOT/manifests/val.jsonl" \
      --checkpoint "$checkpoint" \
      --output-jsonl "$prediction_dir/predictions.jsonl" \
      --masks-dir "$prediction_dir/masks" \
      --device cuda
    "$PYTHON_BIN" -m modules.change_detection.scripts.evaluate \
      --predictions "$prediction_dir/predictions.jsonl" \
      --references "$OUTPUT_ROOT/manifests/val.jsonl" \
      --output "$prediction_dir/metrics.json"
  done
}

stage_freeze() {
  require_approval recipe-selection.json
  "$PYTHON_BIN" "$CONTROL_UTILS" freeze \
    "$OUTPUT_ROOT" "$EVIDENCE_DIR/OUTPUT_SHA256SUMS"
  cp "$GIT_HEAD_FILE" "$EVIDENCE_DIR/git-head.txt"
  cp "$MANIFEST" "$EVIDENCE_DIR/immutable-manifest.json"
}

[[ $# -ge 1 ]] || die "usage: run_round2.sh <stage> [--fixture] [--seed N] [--resume-from-checkpoint PATH]"
CURRENT_STAGE="$1"; shift
while [[ $# -gt 0 ]]; do
  case "$1" in
    --fixture) FIXTURE=true; shift ;;
    --seed) [[ $# -ge 2 ]] || die "missing seed"; TARGET_SEED="$2"; shift 2 ;;
    --resume-from-checkpoint) [[ $# -ge 2 ]] || die "missing checkpoint"; RESUME_CHECKPOINT="$2"; shift 2 ;;
    *) die "unknown argument: $1" ;;
  esac
done

case "$CURRENT_STAGE" in
  preflight|prepare|baseline|teacher-export|teacher-audit|distill-screen|finalize|replicate|evaluate|freeze) ;;
  *) die "unknown stage: $CURRENT_STAGE" ;;
esac
require_common
if [[ "$CURRENT_STAGE" != "preflight" && "$FIXTURE" != true ]]; then
  verify_git_identity
  verify_git_head_unchanged
fi
if [[ -n "$RESUME_CHECKPOINT" ]]; then
  case "$CURRENT_STAGE" in
    baseline|distill-screen|finalize|replicate) ;;
    *) die "--resume-from-checkpoint is only valid for a training stage" ;;
  esac
fi
"stage_${CURRENT_STAGE//-/_}"
"$PYTHON_BIN" "$CONTROL_UTILS" write-utc "$EVIDENCE_DIR/completed_at_utc.txt"
printf 'stage complete: %s\n' "$CURRENT_STAGE"
