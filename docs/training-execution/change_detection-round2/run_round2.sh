#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'
umask 077

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="${STARVISION_ROOT:-$(git -C "$PACKAGE_DIR" rev-parse --show-toplevel)}"
MANIFEST="$PACKAGE_DIR/immutable-manifest.json"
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

die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

on_error() {
  local code=$?
  if [[ -n "$EVIDENCE_DIR" && -d "$EVIDENCE_DIR" ]]; then
    printf '%s\n' "$code" >"$EVIDENCE_DIR/exit_code.txt"
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"$EVIDENCE_DIR/failed_at_utc.txt"
  fi
  printf 'change_detection round2 failed: stage=%s exit=%s\n' "$CURRENT_STAGE" "$code" >&2
  exit "$code"
}
trap on_error ERR INT TERM

manifest_sha256() { sha256sum "$MANIFEST" | awk '{print $1}'; }

verify_package() {
  (cd "$PACKAGE_DIR" && sha256sum -c SHA256SUMS)
  "$PYTHON_BIN" -m json.tool "$MANIFEST" >/dev/null
  "$PYTHON_BIN" -m json.tool "$PACKAGE_DIR/final-selection.template.json" >/dev/null
}

require_common() {
  command -v git >/dev/null || die "git is required"
  command -v sha256sum >/dev/null || die "sha256sum is required"
  command -v "$PYTHON_BIN" >/dev/null || die "PYTHON_BIN is not executable"
  [[ -n "$OUTPUT_ROOT" ]] || die "OUTPUT_ROOT is required"
  mkdir -p "$OUTPUT_ROOT"
  OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd -P)"
  [[ "$OUTPUT_ROOT" != "$ROOT" && "$OUTPUT_ROOT" != "$ROOT/docs" ]] || die "unsafe OUTPUT_ROOT"
  EVIDENCE_DIR="$OUTPUT_ROOT/evidence/$CURRENT_STAGE"
  mkdir -p "$EVIDENCE_DIR"
}

verify_git_identity() {
  [[ "$(git -C "$ROOT" branch --show-current)" == "main" ]] || die "training checkout must be on main"
  git -C "$ROOT" merge-base --is-ancestor 359a7c3fcee42be1a5e70afb4ef52180de29f57b HEAD || die "required main baseline is missing"
  [[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=normal)" ]] || die "Git worktree must be clean"
}

require_resources() {
  [[ -d "$DATA_ROOT" ]] || die "DATA_ROOT is required and must contain images/{train,val,test}"
  [[ -d "$TEACHER_REPO" ]] || die "TEACHER_REPO is required"
  [[ -f "$TEACHER_CHECKPOINT" ]] || die "TEACHER_CHECKPOINT is required"
  [[ "$(sha256sum "$TEACHER_CHECKPOINT" | awk '{print $1}')" == "34c6926342c40fdd6d50b43d50257cb46cb6b61763448de9ee551828a64b3eb9" ]] || die "teacher checkpoint SHA256 mismatch"
  [[ "$(sha256sum "$TEACHER_REPO/model/pretrained/mit_b1.pth" | awk '{print $1}')" == "26f8b1a980ad08ddda46f82ba5008b2f6322f11939d59313285c4b477bfe60b1" ]] || die "teacher SegFormer-B1 initialization weight SHA256 mismatch"
}

require_approval() {
  local name="$1" path
  [[ -n "$APPROVAL_ROOT" && -d "$APPROVAL_ROOT" ]] || die "APPROVAL_ROOT is required"
  path="$APPROVAL_ROOT/$name"
  [[ -f "$path" ]] || die "missing human approval: $path"
  "$PYTHON_BIN" - "$path" "$(manifest_sha256)" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if payload.get("decision") != "approved":
    raise SystemExit("approval decision must equal approved")
if payload.get("manifest_sha256") != sys.argv[2]:
    raise SystemExit("approval manifest SHA256 mismatch")
PY
  cp "$path" "$EVIDENCE_DIR/$name"
  sha256sum "$path" >"$EVIDENCE_DIR/$name.sha256"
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
  nvidia-smi >"$EVIDENCE_DIR/nvidia-smi.txt"
}

stage_prepare() {
  prepare_split train
  prepare_split val
  prepare_split test
  "$PYTHON_BIN" -m modules.change_detection.scripts.audit_data \
    --train-jsonl "$OUTPUT_ROOT/manifests/train.jsonl" \
    --val-jsonl "$OUTPUT_ROOT/manifests/val.jsonl" \
    --test-jsonl "$OUTPUT_ROOT/manifests/test.jsonl" \
    --output "$EVIDENCE_DIR/data-audit.json"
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
  find "$OUTPUT_ROOT" -type f ! -path '*/evidence/freeze/*' -print0 | sort -z | \
    xargs -0 sha256sum >"$EVIDENCE_DIR/OUTPUT_SHA256SUMS"
  git -C "$ROOT" rev-parse HEAD >"$EVIDENCE_DIR/git-head.txt"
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
if [[ -n "$RESUME_CHECKPOINT" ]]; then
  case "$CURRENT_STAGE" in
    baseline|distill-screen|finalize|replicate) ;;
    *) die "--resume-from-checkpoint is only valid for a training stage" ;;
  esac
fi
"stage_${CURRENT_STAGE//-/_}"
date -u +'%Y-%m-%dT%H:%M:%SZ' >"$EVIDENCE_DIR/completed_at_utc.txt"
printf 'stage complete: %s\n' "$CURRENT_STAGE"
