#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────
# change_captioning Round 2 — 4090 controlled-training runner
# Cross-platform: Linux / WSL2 / Windows (Git Bash / MSYS2)
#
# OS-specific operations (sha256sum, stat, df, flock, setsid, find -printf,
# date -u, realpath -m, GPU monitoring, etc.) are delegated to
# control_utils.py so the shell wrapper stays portable.
# ──────────────────────────────────────────────────────────────────────
set -Eeuo pipefail
IFS=$'\n\t'
umask 077

# ── fixed paths ──
PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
MANIFEST="$PACKAGE_DIR/immutable-manifest.json"
CONTROL_UTILS="$PACKAGE_DIR/control_utils.py"
ROOT="${STARVISION_ROOT:-$(git -C "$PACKAGE_DIR" rev-parse --show-toplevel)}"
PYTHON_BIN="${PYTHON_BIN:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"
APPROVAL_ROOT="${APPROVAL_ROOT:-}"
DATA_ROOT="$ROOT/datasets/LEVIR-MCI-dataset"
BASE_MODEL="$ROOT/models/Qwen2-VL-2B-Instruct"
BASELINE_ADAPTER="$ROOT/modules/change_captioning/weights/lora_adapter"
CURRENT_STAGE="bootstrap"
CURRENT_EVIDENCE=""
LOCK_ACQUIRED="false"
RESUME_CHECKPOINT=""
PLATFORM=""

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# ──────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

detect_platform() {
  local uname_val kernel_rel
  uname_val="$(uname -s)"
  case "$uname_val" in
    Linux)
      kernel_rel="$(uname -r)"
      if [[ -n "${WSL_INTEROP:-}" || "$kernel_rel" == *[Mm]icrosoft* ]]; then
        printf '%s\n' "WSL2"
      else
        printf '%s\n' "Linux"
      fi
      ;;
    MINGW*|MSYS*|CYGWIN*) printf '%s\n' "Windows-Git-Bash" ;;
    *) die "unsupported platform from uname -s: $uname_val" ;;
  esac
}

sha256_of() {
  "$PYTHON_BIN" "$CONTROL_UTILS" sha256 "$1"
}

sha256sum_file() {
  "$PYTHON_BIN" "$CONTROL_UTILS" sha256sum-file "$1"
}

manifest_value() {
  "$PYTHON_BIN" "$CONTROL_UTILS" manifest-value "$MANIFEST" "$1"
}

require_env() {
  [[ -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]] || die "PYTHON_BIN must be an executable from the approved environment"
  [[ -n "$OUTPUT_ROOT" ]] || die "OUTPUT_ROOT is required"
  [[ -n "$APPROVAL_ROOT" && -d "$APPROVAL_ROOT" ]] || die "APPROVAL_ROOT must exist"
  [[ ! -w "$APPROVAL_ROOT" ]] || die "APPROVAL_ROOT must be read-only to the agent"
  [[ -f "$CONTROL_UTILS" ]] || die "control_utils.py is required"
  command -v git >/dev/null 2>&1 || die "git is required"
}

on_error() {
  local exit_code=$?
  trap - ERR INT TERM
  if [[ -n "$CURRENT_EVIDENCE" && -d "$CURRENT_EVIDENCE" ]]; then
    printf '%s\n' "$exit_code" >"$CURRENT_EVIDENCE/exit_code.txt" 2>/dev/null || true
    "$PYTHON_BIN" "$CONTROL_UTILS" write-utc "$CURRENT_EVIDENCE/failed_at_utc.txt" || true
    printf '%s\n' "$CURRENT_STAGE" >"$CURRENT_EVIDENCE/failed_stage.txt" 2>/dev/null || true
    git -C "$ROOT" status --porcelain >"$CURRENT_EVIDENCE/git_status_failure.txt" 2>&1 || true
    nvidia-smi >"$CURRENT_EVIDENCE/nvidia_smi_failure.txt" 2>&1 || true
    "$PYTHON_BIN" - "$CURRENT_STAGE" "$exit_code" >"$CURRENT_EVIDENCE/stage_result.json" <<'PY' || true
import json, sys
print(json.dumps({"stage": sys.argv[1], "status": "failed", "exit_code": int(sys.argv[2])}, indent=2))
PY
  fi
  printf 'round2 stopped at stage=%s exit=%s\n' "$CURRENT_STAGE" "$exit_code" >&2
  exit "$exit_code"
}
trap on_error ERR INT TERM

# ──────────────────────────────────────────────────────────────────────
# package & execution readiness
# ──────────────────────────────────────────────────────────────────────

verify_package() {
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-checksums "$PACKAGE_DIR/SHA256SUMS"
  "$PYTHON_BIN" -m json.tool "$MANIFEST" >/dev/null
  "$PYTHON_BIN" -m json.tool "$PACKAGE_DIR/final-selection.template.json" >/dev/null
}

require_execution_ready() {
  [[ "$(manifest_value execution_readiness.ready)" == "true" ]] ||
    die "immutable manifest is documentation-only: module CLI capabilities are not approved; do not train"
}

# ──────────────────────────────────────────────────────────────────────
# resource verification (delegated to control_utils.py)
# ──────────────────────────────────────────────────────────────────────

verify_resource_file() {
  local path="$1" expected_bytes="$2" expected_sha="$3"
  [[ -f "$path" ]] || die "missing resource file: $path"
  [[ "$("$PYTHON_BIN" "$CONTROL_UTILS" file-size "$path")" == "$expected_bytes" ]] ||
    die "resource byte-size mismatch: $path"
  [[ "$(sha256_of "$path")" == "$expected_sha" ]] ||
    die "resource SHA256 mismatch: $path"
}

base_model_manifest_rows() {
  "$PYTHON_BIN" - "$MANIFEST" <<'PY'
import json, pathlib, sys
manifest = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
files = manifest["resources"]["base_model"]["files"]
if not isinstance(files, list) or not files:
    raise SystemExit("base-model runtime file manifest must not be empty")
seen = set()
for entry in files:
    relative = pathlib.PurePosixPath(entry["path"])
    if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 1:
        raise SystemExit(f"unsafe base-model runtime path: {relative}")
    if str(relative) in seen:
        raise SystemExit(f"duplicate base-model runtime path: {relative}")
    seen.add(str(relative))
    if not isinstance(entry["bytes"], int) or entry["bytes"] <= 0:
        raise SystemExit(f"invalid base-model runtime byte count: {relative}")
    if not isinstance(entry["sha256"], str) or len(entry["sha256"]) != 64:
        raise SystemExit(f"invalid base-model runtime SHA256: {relative}")
    print(f"{relative}\t{entry['bytes']}\t{entry['sha256']}")
PY
}

verify_resources() {
  [[ -d "$DATA_ROOT" && ! -w "$DATA_ROOT" ]] || die "dataset must be mounted read-only at $DATA_ROOT"
  [[ -d "$BASE_MODEL" && ! -w "$BASE_MODEL" ]] || die "base model must be mounted read-only at $BASE_MODEL"
  [[ -d "$BASELINE_ADAPTER" && ! -w "$BASELINE_ADAPTER" ]] || die "baseline adapter must be mounted read-only"

  # annotation
  verify_resource_file "$DATA_ROOT/LevirCCcaptions.json" \
    "$(manifest_value resources.dataset.annotation_bytes)" \
    "$(manifest_value resources.dataset.annotation_sha256)"

  # baseline adapter — use control_utils for structured verification
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-baseline-adapter "$MANIFEST" "$BASELINE_ADAPTER" >/dev/null ||
    die "baseline adapter verification failed"

  # base model runtime-critical files
  local model_rows relative expected_bytes expected_sha
  model_rows="$(base_model_manifest_rows)" || die "cannot read base-model runtime file manifest"
  [[ -n "$model_rows" ]] || die "base-model runtime file manifest is empty"
  while IFS=$'\t' read -r relative expected_bytes expected_sha; do
    verify_resource_file "$BASE_MODEL/$relative" "$expected_bytes" "$expected_sha"
  done <<<"$model_rows"

  # base model inventory policy
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-base-model-inventory "$MANIFEST" "$BASE_MODEL" >/dev/null ||
    die "base-model inventory policy mismatch"

  # image tree
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-image-tree "$MANIFEST" "$DATA_ROOT" >/dev/null ||
    die "train/val image tree verification failed"
}

# ──────────────────────────────────────────────────────────────────────
# GPU, CLI, lock, output
# ──────────────────────────────────────────────────────────────────────

verify_gpu() {
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-gpu >/dev/null || die "GPU verification failed"
}

verify_cli_contract() {
  local train_help eval_help
  train_help="$("$PYTHON_BIN" -m modules.change_captioning.scripts.train --help)"
  eval_help="$("$PYTHON_BIN" -m modules.change_captioning.scripts.evaluate --help)"
  for flag in --prepare-round2 --fit-output --dev-output --language --split-seed --augmentation-seed --model-seed --changed-pair-weight --eval-jsonl --early-stopping-patience --max-caption-tokens --checkpoint-save-steps --checkpoint-save-total-limit --resume-from-checkpoint; do
    grep -Fq -- "$flag" <<<"$train_help" || die "training CLI missing required capability: $flag"
  done
  for flag in --generate-predictions --split --manifest --base-model --require-complete --expected-samples --stratify-field; do
    grep -Fq -- "$flag" <<<"$eval_help" || die "evaluation CLI missing required capability: $flag"
  done
}

acquire_lock() {
  [[ "$LOCK_ACQUIRED" == "false" ]] || return 0
  "$PYTHON_BIN" "$CONTROL_UTILS" acquire-lock "$OUTPUT_ROOT/.round2.lock" ||
    die "another round2 process already owns OUTPUT_ROOT"
  LOCK_ACQUIRED="true"
}

initialize_output() {
  local allowed actual marker manifest_sha free_kib
  allowed="$("$PYTHON_BIN" "$CONTROL_UTILS" realpath "$ROOT/modules/change_captioning/outputs/round2")"
  actual="$("$PYTHON_BIN" "$CONTROL_UTILS" realpath "$OUTPUT_ROOT")"
  [[ "$actual" == "$allowed"/* ]] || die "OUTPUT_ROOT must be below modules/change_captioning/outputs/round2"

  manifest_sha="$(sha256_of "$MANIFEST")"
  if [[ ! -e "$OUTPUT_ROOT" ]]; then
    mkdir -p "$OUTPUT_ROOT"
    printf '%s\n' "$manifest_sha" >"$OUTPUT_ROOT/.round2_manifest_sha256"
  fi
  [[ -d "$OUTPUT_ROOT" && -w "$OUTPUT_ROOT" ]] || die "OUTPUT_ROOT must be writable"

  marker="$OUTPUT_ROOT/.round2_manifest_sha256"
  [[ -f "$marker" && "$(tr -d '\r\n' <"$marker")" == "$manifest_sha" ]] ||
    die "OUTPUT_ROOT belongs to another manifest"

  free_kib="$("$PYTHON_BIN" "$CONTROL_UTILS" disk-free-kib "$OUTPUT_ROOT")"
  (( free_kib >= 80 * 1024 * 1024 )) || die "OUTPUT_ROOT has less than 80 GiB free"

  export HF_HOME="$OUTPUT_ROOT/cache/huggingface"
  export TRANSFORMERS_CACHE="$OUTPUT_ROOT/cache/transformers"
  export TORCH_HOME="$OUTPUT_ROOT/cache/torch"
  export XDG_CACHE_HOME="$OUTPUT_ROOT/cache/xdg"
  export TMPDIR="$OUTPUT_ROOT/tmp"
  mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
}

# ──────────────────────────────────────────────────────────────────────
# evidence
# ──────────────────────────────────────────────────────────────────────

capture_preflight_evidence() {
  local dir="$OUTPUT_ROOT/evidence/preflight"
  if [[ -d "$dir" ]]; then
    [[ -f "$dir/stage_result.json" && -f "$dir/immutable-manifest.sha256" ]] ||
      die "existing preflight evidence is incomplete"
    [[ "$(sha256_of "$MANIFEST")" == "$(awk '{print $1}' "$dir/immutable-manifest.sha256")" ]] ||
      die "existing preflight evidence belongs to another manifest"
    return
  fi
  mkdir -p "$dir"
  git -C "$ROOT" rev-parse HEAD >"$dir/git_revision.txt"
  git -C "$ROOT" status --porcelain >"$dir/git_status.txt"
  cp "$MANIFEST" "$dir/immutable-manifest.json"
  sha256sum_file "$MANIFEST" >"$dir/immutable-manifest.sha256"
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-checksums "$PACKAGE_DIR/SHA256SUMS" >"$dir/package_sha256_check.txt"
  "$PYTHON_BIN" --version >"$dir/environment.txt" 2>&1
  "$PYTHON_BIN" -m pip check >>"$dir/environment.txt" 2>&1 || true
  "$PYTHON_BIN" -m pip freeze >"$dir/pip-freeze.txt" 2>&1 || true
  "$PYTHON_BIN" - >"$dir/runtime-versions.json" <<'PY'
import importlib, json
versions = {}
for name in ("torch", "transformers", "peft", "bitsandbytes", "PIL"):
    module = importlib.import_module(name)
    versions[name] = getattr(module, "__version__", "unknown")
import torch
versions["torch_cuda"] = torch.version.cuda
versions["cudnn"] = torch.backends.cudnn.version()
print(json.dumps(versions, indent=2, sort_keys=True))
PY
  {
    printf '%s\n' 'verified: annotation, baseline adapter, runtime-critical base-model files, and train/val A/B image tree'
    printf '%s\n' 'base-model distribution metadata is inventory-only and cannot bypass a runtime-file mismatch'
    printf '%s\n' 'test image files were not opened or hashed'
    printf '%s\n' 'base-model runtime files (actual SHA256, bytes, relative path):'
    while IFS=$'\t' read -r relative expected_bytes expected_sha; do
      printf '%s\t%s\t%s\n' \
        "$(sha256_of "$BASE_MODEL/$relative")" \
        "$("$PYTHON_BIN" "$CONTROL_UTILS" file-size "$BASE_MODEL/$relative")" \
        "$relative"
    done <<<"$(base_model_manifest_rows)"
  } >"$dir/resource_sha256_check.txt"
  "$PYTHON_BIN" "$CONTROL_UTILS" inventory-files "$BASE_MODEL" >"$dir/base_model_inventory.tsv"
  nvidia-smi >"$dir/nvidia_smi_start.txt" 2>&1 || true
  "$PYTHON_BIN" "$CONTROL_UTILS" write-utc "$dir/completed_at_utc.txt"
  "$PYTHON_BIN" - >"$dir/stage_result.json" <<'PY'
import json
print(json.dumps({"stage": "preflight", "status": "completed"}, indent=2))
PY
}

# ──────────────────────────────────────────────────────────────────────
# stage lifecycle
# ──────────────────────────────────────────────────────────────────────

require_preflight_marker() {
  [[ -f "$OUTPUT_ROOT/evidence/preflight/git_revision.txt" ]] || die "preflight evidence missing"
}

next_resume_evidence_dir() {
  local evidence_root="$1" attempt=1 candidate
  while true; do
    candidate="$evidence_root/resume_$(printf '%03d' "$attempt")"
    if [[ ! -e "$candidate" ]]; then
      printf '%s' "$candidate"
      return 0
    fi
    attempt=$((attempt + 1))
  done
}

begin_stage() {
  local mode="${2:-fresh}" stage_root
  CURRENT_STAGE="$1"
  stage_root="$OUTPUT_ROOT/evidence/$1"
  if [[ "$mode" == "resume" ]]; then
    [[ -d "$stage_root" ]] || die "resume stage evidence is missing: $stage_root"
    [[ ! -f "$stage_root/completed_at_utc.txt" ]] || die "completed stage cannot be resumed: $1"
    CURRENT_EVIDENCE="$(next_resume_evidence_dir "$stage_root")"
  else
    CURRENT_EVIDENCE="$stage_root"
    [[ ! -e "$CURRENT_EVIDENCE" ]] || die "stage evidence already exists: $CURRENT_EVIDENCE"
  fi
  mkdir -p "$CURRENT_EVIDENCE"
  git -C "$ROOT" rev-parse HEAD >"$CURRENT_EVIDENCE/git_revision.txt"
  git -C "$ROOT" status --porcelain >"$CURRENT_EVIDENCE/git_status.txt"
  cp "$MANIFEST" "$CURRENT_EVIDENCE/immutable-manifest.json"
  sha256sum_file "$MANIFEST" >"$CURRENT_EVIDENCE/immutable-manifest.sha256"
  cp "$OUTPUT_ROOT/evidence/preflight/runtime-versions.json" "$CURRENT_EVIDENCE/runtime-versions.json" 2>/dev/null || true
  printf '%q %q' "$PACKAGE_DIR/run_round2.sh" "$CURRENT_STAGE" >"$CURRENT_EVIDENCE/command.txt"
  if [[ "$mode" == "resume" ]]; then
    printf ' %q %q' --resume-from-checkpoint "$RESUME_CHECKPOINT" >>"$CURRENT_EVIDENCE/command.txt"
  fi
  printf '\n' >>"$CURRENT_EVIDENCE/command.txt"
  "$PYTHON_BIN" - "$MANIFEST" "$CURRENT_STAGE" >"$CURRENT_EVIDENCE/config_snapshot.json" <<'PY'
import json, pathlib, sys
manifest = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(json.dumps({
    "stage": sys.argv[2],
    "strategy": manifest["strategy"],
    "data_protocol": manifest["data_protocol"],
    "seeds": manifest["seeds"],
    "fixed_training": manifest["fixed_training"],
    "search_matrix": manifest["search_matrix"],
}, indent=2, sort_keys=True))
PY
  nvidia-smi >"$CURRENT_EVIDENCE/nvidia_smi_start.txt" 2>&1 || true
}

# ──────────────────────────────────────────────────────────────────────
# GPU-monitored execution (delegated to control_utils.py)
# ──────────────────────────────────────────────────────────────────────

run_monitored() {
  local samples="$1" log="$2"
  shift 2
  local limit_file="${samples}.memory-limit-exceeded"
  rm -f "$limit_file"

  "$PYTHON_BIN" "$CONTROL_UTILS" run-monitored \
    --samples-csv "$samples" \
    --log "$log" \
    --memory-limit 22528 \
    -- "$@"
  local status=$?

  if [[ -f "$limit_file" ]]; then
    die "GPU monitor stopped workload process group: $(tr -d '\r\n' <"$limit_file")"
  fi
  return "$status"
}

finish_stage() {
  nvidia-smi >"$CURRENT_EVIDENCE/nvidia_smi_end.txt" 2>&1 || true
  git -C "$ROOT" status --porcelain >"$CURRENT_EVIDENCE/git_status_postflight.txt" 2>&1 || true
  local completed snapshot temp_snapshot
  "$PYTHON_BIN" "$CONTROL_UTILS" write-utc "$CURRENT_EVIDENCE/completed_at_utc.txt"
  completed="$(cat "$CURRENT_EVIDENCE/completed_at_utc.txt")"
  "$PYTHON_BIN" - "$CURRENT_STAGE" "$completed" >"$CURRENT_EVIDENCE/stage_result.json" <<'PY'
import json, sys
print(json.dumps({
    "stage": sys.argv[1], "status": "completed",
    "completed_at_utc": sys.argv[2],
    "not_applicable_evidence": [
        "selection_snapshot.json when the stage has no preceding human gate",
        "checkpoint_sha256.txt when the stage does not create a checkpoint",
    ],
}, indent=2))
PY
  local stage_root="$OUTPUT_ROOT/evidence/$CURRENT_STAGE"
  if [[ "$CURRENT_EVIDENCE" != "$stage_root" ]]; then
    [[ ! -e "$stage_root/completed_at_utc.txt" ]] || die "stage completion marker already exists"
    cp "$CURRENT_EVIDENCE/completed_at_utc.txt" "$stage_root/completed_at_utc.txt"
    sha256sum_file "$CURRENT_EVIDENCE/completed_at_utc.txt" >"$stage_root/resume-completion.sha256"
  fi
  snapshot="$CURRENT_EVIDENCE/output_sha256_snapshot.txt"
  temp_snapshot="$(mktemp)"
  "$PYTHON_BIN" "$CONTROL_UTILS" sha256-dir "$OUTPUT_ROOT" >"$temp_snapshot"
  mv "$temp_snapshot" "$snapshot"
  CURRENT_EVIDENCE=""
}

# ──────────────────────────────────────────────────────────────────────
# selection / approval
# ──────────────────────────────────────────────────────────────────────

validate_selection() {
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-approval \
    "$APPROVAL_ROOT/$1" "$MANIFEST" "$2" "$OUTPUT_ROOT" "$3" >/dev/null ||
    die "selection validation failed: $1"
}

snapshot_selection() {
  local filename="$1"
  cp "$APPROVAL_ROOT/$filename" "$CURRENT_EVIDENCE/selection_snapshot.json"
  sha256sum_file "$CURRENT_EVIDENCE/selection_snapshot.json" >"$CURRENT_EVIDENCE/selection_snapshot.sha256"
}

selection_field() {
  local path="$1" expected_type="$2" field="$3"
  "$PYTHON_BIN" - "$path" "$MANIFEST" "$expected_type" "$field" <<'PY'
import hashlib, json, pathlib, sys
selection_path, manifest_path = map(pathlib.Path, sys.argv[1:3])
expected_type, field = sys.argv[3:5]
payload = json.loads(selection_path.read_text(encoding="utf-8"))
digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
if payload.get("template_only") is not False:
    raise SystemExit("selection is still a template")
if payload.get("selection_type") != expected_type:
    raise SystemExit("selection_type mismatch")
if payload.get("immutable_manifest_sha256") != digest:
    raise SystemExit("selection manifest SHA256 mismatch")
if payload.get("decision") != "approved":
    raise SystemExit("selection decision is not approved")
selected = payload.get("selected", {})
if field == "@no_deployment_candidate":
    print("true" if payload.get("no_deployment_candidate") is True else "false")
    raise SystemExit(0)
if field not in selected or selected[field] is None:
    raise SystemExit(f"selection lacks selected.{field}")
print(selected[field])
PY
}

require_stage_complete() {
  [[ -f "$OUTPUT_ROOT/evidence/$1/completed_at_utc.txt" ]] || die "required prior stage is incomplete: $1"
}

# ──────────────────────────────────────────────────────────────────────
# prepare & baseline
# ──────────────────────────────────────────────────────────────────────

validate_prepared_split() {
  "$PYTHON_BIN" "$CONTROL_UTILS" validate-prepared-split \
    "$OUTPUT_ROOT/prepared/fit.jsonl" \
    "$OUTPUT_ROOT/prepared/dev.jsonl" \
    "$OUTPUT_ROOT/prepared/leakage-check.json" >/dev/null ||
    die "prepared split validation failed"
}

prepare_and_baseline() {
  require_preflight_marker
  begin_stage "prepare-and-baseline"
  mkdir -p "$OUTPUT_ROOT/prepared" "$OUTPUT_ROOT/baseline"

  printf '%q ' "$PYTHON_BIN" -m modules.change_captioning.scripts.train --prepare-round2 --data-root "$DATA_ROOT" --annotation-file LevirCCcaptions.json --fit-output "$OUTPUT_ROOT/prepared/fit.jsonl" --dev-output "$OUTPUT_ROOT/prepared/dev.jsonl" --language en --split-seed 20260710 --augmentation-seed 3407 >"$CURRENT_EVIDENCE/prepare-command.txt"
  printf '\n' >>"$CURRENT_EVIDENCE/prepare-command.txt"
  cp "$CURRENT_EVIDENCE/prepare-command.txt" "$CURRENT_EVIDENCE/command.txt"

  "$PYTHON_BIN" -m modules.change_captioning.scripts.train \
    --prepare-round2 --data-root "$DATA_ROOT" --annotation-file LevirCCcaptions.json \
    --fit-output "$OUTPUT_ROOT/prepared/fit.jsonl" --dev-output "$OUTPUT_ROOT/prepared/dev.jsonl" \
    --language en --split-seed 20260710 --augmentation-seed 3407 \
    2>&1 | tee "$CURRENT_EVIDENCE/prepare.log" "$OUTPUT_ROOT/prepared/split-summary.json"

  validate_prepared_split

  printf '%q ' "$PYTHON_BIN" -m modules.change_captioning.scripts.evaluate --generate-predictions --data-root "$DATA_ROOT" --annotation-file LevirCCcaptions.json --split val --adapter-path "$BASELINE_ADAPTER" --base-model "$BASE_MODEL" --language en --predictions "$OUTPUT_ROOT/baseline/predictions.jsonl" --references "$OUTPUT_ROOT/baseline/references.jsonl" --output "$OUTPUT_ROOT/baseline/metrics.json" --stratify-field changeflag --require-complete --expected-samples 1333 >"$CURRENT_EVIDENCE/evaluate-command.txt"
  printf '\n' >>"$CURRENT_EVIDENCE/evaluate-command.txt"
  cat "$CURRENT_EVIDENCE/evaluate-command.txt" >>"$CURRENT_EVIDENCE/command.txt"

  run_monitored "$CURRENT_EVIDENCE/gpu_samples.csv" "$CURRENT_EVIDENCE/baseline.log" \
    "$PYTHON_BIN" -m modules.change_captioning.scripts.evaluate \
    --generate-predictions --data-root "$DATA_ROOT" --annotation-file LevirCCcaptions.json \
    --split val --adapter-path "$BASELINE_ADAPTER" --base-model "$BASE_MODEL" --language en \
    --predictions "$OUTPUT_ROOT/baseline/predictions.jsonl" --references "$OUTPUT_ROOT/baseline/references.jsonl" \
    --output "$OUTPUT_ROOT/baseline/metrics.json" --stratify-field changeflag \
    --require-complete --expected-samples 1333

  finish_stage
}

# ──────────────────────────────────────────────────────────────────────
# training candidates
# ──────────────────────────────────────────────────────────────────────

verify_candidate_complete() {
  local run_dir="$1"
  [[ -f "$run_dir/RUN_COMPLETED" && -f "$run_dir/RUN_SHA256SUMS" ]] || return 1
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-checksums "$run_dir/RUN_SHA256SUMS" >/dev/null 2>&1 ||
    die "completed candidate artifact hash mismatch: $run_dir"
}

validate_resume_checkpoint() {
  local run_dir="$1" requested="$2" adapter_root checkpoint_real filename
  [[ -d "$run_dir" ]] || die "resume candidate output is missing: $run_dir"
  adapter_root="$("$PYTHON_BIN" "$CONTROL_UTILS" realpath "$run_dir/adapter")"
  checkpoint_real="$("$PYTHON_BIN" "$CONTROL_UTILS" realpath "$requested")" ||
    die "resume checkpoint does not exist: $requested"
  [[ "$checkpoint_real" == "$adapter_root"/checkpoint-* ]] ||
    die "resume checkpoint is outside controlled candidate output"
  for filename in trainer_state.json optimizer.pt scheduler.pt rng_state.pth; do
    [[ -f "$checkpoint_real/$filename" ]] ||
      die "resume checkpoint lacks required state: $filename"
  done
  [[ -f "$checkpoint_real/adapter_model.safetensors" ||
     -f "$checkpoint_real/adapter_model.bin" ||
     -f "$checkpoint_real/model.safetensors" ||
     -f "$checkpoint_real/pytorch_model.bin" ]] ||
    die "resume checkpoint lacks required state: adapter/model weights"
  [[ ! -f "$run_dir/adapter/adapter_model.safetensors" &&
     ! -f "$run_dir/adapter/adapter_model.bin" ]] ||
    die "final adapter already exists; training recovery is not permitted"
  printf '%s' "$checkpoint_real"
}

run_candidate() {
  local phase="$1" candidate="$2" rank="$3" alpha="$4" targets="$5" lr="$6" seed="$7" epochs="$8"
  local run_dir="$OUTPUT_ROOT/runs/$phase/$candidate/seed-$seed"
  local resume_checkpoint="" command_file config_file train_samples train_log temp_config
  local checkpoint_steps checkpoint_limit
  checkpoint_steps="$(manifest_value fixed_training.checkpoint_save_steps)"
  checkpoint_limit="$(manifest_value fixed_training.checkpoint_save_total_limit)"

  if [[ -n "$RESUME_CHECKPOINT" ]]; then
    if verify_candidate_complete "$run_dir"; then
      printf 'verified and skipped completed candidate: %s\n' "$run_dir" | tee -a "$CURRENT_EVIDENCE/command.txt"
      return 0
    fi
    resume_checkpoint="$(validate_resume_checkpoint "$run_dir" "$RESUME_CHECKPOINT")"
    command_file="$CURRENT_EVIDENCE/${phase}-${candidate}-resume-command.txt"
    train_samples="$CURRENT_EVIDENCE/${phase}-${candidate}-gpu-train-samples.csv"
    train_log="$CURRENT_EVIDENCE/${phase}-${candidate}-train.log"
  else
    [[ ! -e "$run_dir" ]] || die "candidate output already exists: $run_dir"
    mkdir -p "$run_dir"
    command_file="$run_dir/command.txt"
    train_samples="$run_dir/gpu_train_samples.csv"
    train_log="$run_dir/train.log"
  fi

  local command=(
    "$PYTHON_BIN" -m modules.change_captioning.scripts.train
    --train-jsonl "$OUTPUT_ROOT/prepared/fit.jsonl"
    --eval-jsonl "$OUTPUT_ROOT/prepared/dev.jsonl"
    --base-model "$BASE_MODEL" --output "$run_dir/adapter" --language en
    --lora-r "$rank" --lora-alpha "$alpha" --lora-target-modules "$targets"
    --learning-rate "$lr" --epochs "$epochs" --batch-size 1
    --gradient-accumulation-steps 4 --use-4bit --precision bf16
    --split-seed 20260710 --augmentation-seed 3407 --model-seed "$seed"
    --changed-pair-weight 1.5 --early-stopping-patience 1
    --max-caption-tokens 150
    --checkpoint-save-steps "$checkpoint_steps"
    --checkpoint-save-total-limit "$checkpoint_limit"
  )

  config_file="$run_dir/config_snapshot.json"
  if [[ -n "$resume_checkpoint" ]]; then
    [[ -f "$config_file" ]] || die "resume candidate lacks original config snapshot"
    temp_config="$(mktemp)"
    "${command[@]}" --dry-run >"$temp_config"
    if ! cmp -s "$temp_config" "$config_file"; then
      rm -f "$temp_config"
      die "resume candidate run identity mismatch"
    fi
    rm -f "$temp_config"
    command+=(--resume-from-checkpoint "$resume_checkpoint")
  else
    "${command[@]}" --dry-run >"$config_file"
  fi

  printf '%q ' "${command[@]}" >"$command_file"
  printf '\n' >>"$command_file"
  cat "$command_file" >>"$CURRENT_EVIDENCE/command.txt"
  run_monitored "$train_samples" "$train_log" "${command[@]}"

  if [[ -n "$resume_checkpoint" ]]; then
    RESUME_CHECKPOINT=""
  fi

  "$PYTHON_BIN" "$CONTROL_UTILS" sha256-dir "$run_dir/adapter" >"$run_dir/checkpoint_sha256.txt"

  printf '%q ' "$PYTHON_BIN" -m modules.change_captioning.scripts.evaluate --generate-predictions --data-root "$DATA_ROOT" --manifest "$OUTPUT_ROOT/prepared/dev.jsonl" --adapter-path "$run_dir/adapter" --base-model "$BASE_MODEL" --language en --predictions "$run_dir/dev-predictions.jsonl" --references "$run_dir/dev-references.jsonl" --output "$run_dir/dev-metrics.json" --stratify-field changeflag --require-complete --expected-samples 682 >"$run_dir/evaluate-command.txt"
  printf '\n' >>"$run_dir/evaluate-command.txt"
  cat "$run_dir/evaluate-command.txt" >>"$CURRENT_EVIDENCE/command.txt"

  run_monitored "$run_dir/gpu_eval_samples.csv" "$run_dir/evaluate.log" \
    "$PYTHON_BIN" -m modules.change_captioning.scripts.evaluate \
    --generate-predictions --data-root "$DATA_ROOT" --manifest "$OUTPUT_ROOT/prepared/dev.jsonl" \
    --adapter-path "$run_dir/adapter" --base-model "$BASE_MODEL" --language en \
    --predictions "$run_dir/dev-predictions.jsonl" --references "$run_dir/dev-references.jsonl" \
    --output "$run_dir/dev-metrics.json" --stratify-field changeflag --require-complete \
    --expected-samples 682

  "$PYTHON_BIN" "$CONTROL_UTILS" write-utc "$run_dir/RUN_COMPLETED"
  "$PYTHON_BIN" "$CONTROL_UTILS" sha256-dir "$run_dir" >"$run_dir/RUN_SHA256SUMS"
}

# ──────────────────────────────────────────────────────────────────────
# stage: capacity-screen
# ──────────────────────────────────────────────────────────────────────

capacity_params() {
  local capacity="$1"
  case "$capacity" in
    attn-r16) printf '16\t32\tq_proj,k_proj,v_proj,o_proj\n' ;;
    attn-r32) printf '32\t64\tq_proj,k_proj,v_proj,o_proj\n' ;;
    attn-r64) printf '64\t128\tq_proj,k_proj,v_proj,o_proj\n' ;;
    legacy-r64-all) printf '64\t128\tq_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj\n' ;;
    *) die "capacity selection is outside immutable matrix: $capacity" ;;
  esac
}

capacity_screen() {
  require_preflight_marker
  require_stage_complete "prepare-and-baseline"
  if [[ -n "$RESUME_CHECKPOINT" ]]; then
    begin_stage "capacity-screen" resume
  else
    begin_stage "capacity-screen"
  fi
  run_candidate capacity attn-r16 16 32 q_proj,k_proj,v_proj,o_proj 0.0001 42 1
  run_candidate capacity attn-r32 32 64 q_proj,k_proj,v_proj,o_proj 0.0001 42 1
  run_candidate capacity attn-r64 64 128 q_proj,k_proj,v_proj,o_proj 0.0001 42 1
  run_candidate capacity legacy-r64-all 64 128 q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj 0.0001 42 1
  [[ -z "$RESUME_CHECKPOINT" ]] || die "resume checkpoint did not match any capacity candidate"
  finish_stage
}

# ──────────────────────────────────────────────────────────────────────
# stage: learning-rate-screen
# ──────────────────────────────────────────────────────────────────────

learning_rate_screen() {
  require_preflight_marker
  require_stage_complete "capacity-screen"
  validate_selection capacity-selection.json capacity-selection capacity-screen
  if [[ -n "$RESUME_CHECKPOINT" ]]; then
    begin_stage "learning-rate-screen" resume
  else
    begin_stage "learning-rate-screen"
  fi
  snapshot_selection capacity-selection.json
  local capacity rank alpha targets
  capacity="$(selection_field "$CURRENT_EVIDENCE/selection_snapshot.json" capacity-selection capacity_id)"
  IFS=$'\t' read -r rank alpha targets <<<"$(capacity_params "$capacity")"
  run_candidate learning-rate "$capacity-lr-5e-5" "$rank" "$alpha" "$targets" 0.00005 42 1
  run_candidate learning-rate "$capacity-lr-1e-4" "$rank" "$alpha" "$targets" 0.0001 42 1
  run_candidate learning-rate "$capacity-lr-2e-4" "$rank" "$alpha" "$targets" 0.0002 42 1
  [[ -z "$RESUME_CHECKPOINT" ]] || die "resume checkpoint did not match any learning-rate candidate"
  finish_stage
}

# ──────────────────────────────────────────────────────────────────────
# stage: three-seed-final-training
# ──────────────────────────────────────────────────────────────────────

three_seed_final_training() {
  require_preflight_marker
  require_stage_complete "learning-rate-screen"
  validate_selection hyperparameter-selection.json hyperparameter-selection learning-rate-screen
  if [[ -n "$RESUME_CHECKPOINT" ]]; then
    begin_stage "three-seed-final-training" resume
  else
    begin_stage "three-seed-final-training"
  fi
  snapshot_selection hyperparameter-selection.json
  local capacity h1_capacity lr rank alpha targets
  capacity="$(selection_field "$CURRENT_EVIDENCE/selection_snapshot.json" hyperparameter-selection capacity_id)"
  h1_capacity="$(selection_field "$OUTPUT_ROOT/evidence/learning-rate-screen/selection_snapshot.json" capacity-selection capacity_id)"
  [[ "$capacity" == "$h1_capacity" ]] || die "H2 capacity differs from the H1-approved capacity"
  lr="$(selection_field "$CURRENT_EVIDENCE/selection_snapshot.json" hyperparameter-selection learning_rate)"
  case "$lr" in 0.00005|0.0001|0.0002) ;; *) die "learning rate outside immutable matrix" ;; esac
  IFS=$'\t' read -r rank alpha targets <<<"$(capacity_params "$capacity")"
  for seed in 42 17 73; do
    run_candidate final "$capacity-lr-$lr" "$rank" "$alpha" "$targets" "$lr" "$seed" 3
  done
  [[ -z "$RESUME_CHECKPOINT" ]] || die "resume checkpoint did not match any final seed"
  finish_stage
}

# ──────────────────────────────────────────────────────────────────────
# stage: selected-checkpoint-full-val
# ──────────────────────────────────────────────────────────────────────

selected_checkpoint_full_val() {
  require_preflight_marker
  require_stage_complete "three-seed-final-training"
  validate_selection checkpoint-selection.json checkpoint-selection three-seed-final-training
  begin_stage "selected-checkpoint-full-val"
  snapshot_selection checkpoint-selection.json
  local checkpoint expected_sha actual_sha selected_seed no_candidate
  no_candidate="$(selection_field "$CURRENT_EVIDENCE/selection_snapshot.json" checkpoint-selection @no_deployment_candidate)"
  [[ "$no_candidate" == "false" ]] || die "H3 selected no deployment candidate; full val is forbidden"
  selected_seed="$(selection_field "$CURRENT_EVIDENCE/selection_snapshot.json" checkpoint-selection model_seed)"
  case "$selected_seed" in 42|17|73) ;; *) die "selected model seed is outside the immutable set" ;; esac
  checkpoint="$(selection_field "$CURRENT_EVIDENCE/selection_snapshot.json" checkpoint-selection checkpoint_path)"
  expected_sha="$(selection_field "$CURRENT_EVIDENCE/selection_snapshot.json" checkpoint-selection checkpoint_sha256)"
  [[ "$checkpoint" == "$OUTPUT_ROOT"/* && -f "$checkpoint" ]] || die "selected checkpoint must be inside OUTPUT_ROOT"
  [[ "$checkpoint" == *"/runs/final/"*"/seed-$selected_seed/"* ]] || die "checkpoint path does not match the H3-selected final seed"
  actual_sha="$(sha256_of "$checkpoint")"
  [[ "$actual_sha" == "$expected_sha" ]] || die "selected checkpoint SHA256 mismatch"
  mkdir -p "$OUTPUT_ROOT/final-val"
  printf '%q ' "$PYTHON_BIN" -m modules.change_captioning.scripts.evaluate --generate-predictions --data-root "$DATA_ROOT" --annotation-file LevirCCcaptions.json --split val --adapter-path "$(dirname "$checkpoint")" --base-model "$BASE_MODEL" --language en --predictions "$OUTPUT_ROOT/final-val/predictions.jsonl" --references "$OUTPUT_ROOT/final-val/references.jsonl" --output "$OUTPUT_ROOT/final-val/metrics.json" --stratify-field changeflag --require-complete --expected-samples 1333 >"$CURRENT_EVIDENCE/command.txt"
  printf '\n' >>"$CURRENT_EVIDENCE/command.txt"
  run_monitored "$CURRENT_EVIDENCE/gpu_samples.csv" "$CURRENT_EVIDENCE/full-val.log" \
    "$PYTHON_BIN" -m modules.change_captioning.scripts.evaluate \
    --generate-predictions --data-root "$DATA_ROOT" --annotation-file LevirCCcaptions.json \
    --split val --adapter-path "$(dirname "$checkpoint")" --base-model "$BASE_MODEL" --language en \
    --predictions "$OUTPUT_ROOT/final-val/predictions.jsonl" --references "$OUTPUT_ROOT/final-val/references.jsonl" \
    --output "$OUTPUT_ROOT/final-val/metrics.json" --stratify-field changeflag \
    --require-complete --expected-samples 1333
  finish_stage
}

# ──────────────────────────────────────────────────────────────────────
# stage: evidence-freeze
# ──────────────────────────────────────────────────────────────────────

evidence_freeze() {
  require_preflight_marker
  require_stage_complete "selected-checkpoint-full-val"
  begin_stage "evidence-freeze"
  "$PYTHON_BIN" "$CONTROL_UTILS" freeze "$OUTPUT_ROOT" "$CURRENT_EVIDENCE/final-output-sha256.txt"
  finish_stage
  # Make evidence read-only (best-effort; no-op on Windows)
  chmod -R a-w "$OUTPUT_ROOT/evidence" 2>/dev/null || true
}

# ──────────────────────────────────────────────────────────────────────
# preflight (top-level gate)
# ──────────────────────────────────────────────────────────────────────

preflight() {
  CURRENT_STAGE="preflight"
  PLATFORM="$(detect_platform)"
  printf 'round2 platform=%s\n' "$PLATFORM"
  require_env
  verify_package
  require_execution_ready
  "$PYTHON_BIN" "$CONTROL_UTILS" verify-git-identity "$MANIFEST" "$ROOT" >/dev/null ||
    die "Git identity verification failed"
  verify_cli_contract
  verify_resources
  verify_gpu
  initialize_output
  acquire_lock
  capture_preflight_evidence
  printf 'preflight passed\n'
}

# ──────────────────────────────────────────────────────────────────────
# usage & dispatch
# ──────────────────────────────────────────────────────────────────────

usage() {
  cat <<'EOF'
Usage:
  run_round2.sh preflight
  run_round2.sh prepare-and-baseline
  run_round2.sh capacity-screen [--resume-from-checkpoint <same-run-checkpoint-dir>]
  run_round2.sh learning-rate-screen [--resume-from-checkpoint <same-run-checkpoint-dir>]
  run_round2.sh three-seed-final-training [--resume-from-checkpoint <same-run-checkpoint-dir>]
  run_round2.sh selected-checkpoint-full-val
  run_round2.sh evidence-freeze
EOF
}

parse_resume_option() {
  RESUME_CHECKPOINT=""
  [[ "$#" -eq 0 ]] && return 0
  [[ "$#" -eq 2 && "$1" == "--resume-from-checkpoint" ]] ||
    die "recovery only accepts --resume-from-checkpoint <checkpoint-dir>"
  RESUME_CHECKPOINT="$2"
}

[[ $# -ge 1 ]] || { usage; exit 2; }
case "$1" in
  preflight)
    [[ $# -eq 1 ]] || die "preflight does not accept recovery arguments"
    preflight
    ;;
  prepare-and-baseline)
    [[ $# -eq 1 ]] || die "prepare-and-baseline does not accept recovery arguments"
    prepare_and_baseline
    ;;
  capacity-screen)
    parse_resume_option "${@:2}"
    capacity_screen
    ;;
  learning-rate-screen)
    parse_resume_option "${@:2}"
    learning_rate_screen
    ;;
  three-seed-final-training)
    parse_resume_option "${@:2}"
    three_seed_final_training
    ;;
  selected-checkpoint-full-val)
    [[ $# -eq 1 ]] || die "selected-checkpoint-full-val does not accept recovery arguments"
    selected_checkpoint_full_val
    ;;
  evidence-freeze)
    [[ $# -eq 1 ]] || die "evidence-freeze does not accept recovery arguments"
    evidence_freeze
    ;;
  *) usage; exit 2 ;;
esac
