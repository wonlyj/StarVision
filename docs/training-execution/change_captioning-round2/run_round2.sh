#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'
umask 077

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
MANIFEST="$PACKAGE_DIR/immutable-manifest.json"
ROOT="${STARVISION_ROOT:-$(git -C "$PACKAGE_DIR" rev-parse --show-toplevel)}"
PYTHON_BIN="${PYTHON_BIN:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"
APPROVAL_ROOT="${APPROVAL_ROOT:-}"
DATA_ROOT="$ROOT/datasets/LEVIR-MCI-dataset"
BASE_MODEL="$ROOT/models/Qwen2-VL-2B-Instruct"
BASELINE_ADAPTER="$ROOT/modules/change_captioning/weights/lora_adapter"
RUNNER_PID="$$"
MONITOR_PID=""
WORKLOAD_PID=""
MONITOR_LIMIT_FILE=""
CURRENT_STAGE="bootstrap"
CURRENT_EVIDENCE=""

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

stop_monitor() {
  if [[ -n "$MONITOR_PID" ]]; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
    MONITOR_PID=""
  fi
}

stop_workload() {
  if [[ -n "$WORKLOAD_PID" ]]; then
    kill -TERM -- "-$WORKLOAD_PID" 2>/dev/null || true
    wait "$WORKLOAD_PID" 2>/dev/null || true
    WORKLOAD_PID=""
  fi
}

on_error() {
  local exit_code=$?
  stop_monitor
  stop_workload
  if [[ -n "$CURRENT_EVIDENCE" && -d "$CURRENT_EVIDENCE" ]]; then
    printf '%s\n' "$exit_code" >"$CURRENT_EVIDENCE/exit_code.txt"
    printf '%s\n' "$CURRENT_STAGE" >"$CURRENT_EVIDENCE/failed_stage.txt"
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"$CURRENT_EVIDENCE/failed_at_utc.txt"
    git -C "$ROOT" status --porcelain >"$CURRENT_EVIDENCE/git_status_failure.txt" 2>&1 || true
    nvidia-smi >"$CURRENT_EVIDENCE/nvidia_smi_failure.txt" 2>&1 || true
    "$PYTHON_BIN" - "$CURRENT_STAGE" "$exit_code" >"$CURRENT_EVIDENCE/stage_result.json" <<'PY' || true
import json
import sys

print(json.dumps({
    "stage": sys.argv[1],
    "status": "failed",
    "exit_code": int(sys.argv[2]),
}, indent=2))
PY
  fi
  printf 'round2 stopped at stage=%s exit=%s\n' "$CURRENT_STAGE" "$exit_code" >&2
  exit "$exit_code"
}
trap on_error ERR INT TERM
trap stop_monitor EXIT

manifest_value() {
  local expression="$1"
  "$PYTHON_BIN" - "$MANIFEST" "$expression" <<'PY'
import json
import pathlib
import sys

payload = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
value = payload
for part in sys.argv[2].split("."):
    value = value[int(part)] if isinstance(value, list) else value[part]
if isinstance(value, bool):
    print("true" if value else "false")
elif isinstance(value, (dict, list)):
    print(json.dumps(value, separators=(",", ":"), sort_keys=True))
else:
    print(value)
PY
}

sha256_of() {
  sha256sum "$1" | awk '{print $1}'
}

require_env() {
  [[ -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]] || die "PYTHON_BIN must be an executable from the approved environment"
  [[ -n "$OUTPUT_ROOT" ]] || die "OUTPUT_ROOT is required"
  [[ -n "$APPROVAL_ROOT" && -d "$APPROVAL_ROOT" ]] || die "APPROVAL_ROOT must exist"
  [[ ! -w "$APPROVAL_ROOT" ]] || die "APPROVAL_ROOT must be read-only to the agent"
  command -v git >/dev/null || die "git is required"
  command -v sha256sum >/dev/null || die "sha256sum is required"
  command -v nvidia-smi >/dev/null || die "nvidia-smi is required"
  command -v find >/dev/null || die "find is required"
  command -v sort >/dev/null || die "sort is required"
  command -v setsid >/dev/null || die "setsid is required"
}

verify_package() {
  (cd "$PACKAGE_DIR" && sha256sum -c SHA256SUMS)
  "$PYTHON_BIN" -m json.tool "$MANIFEST" >/dev/null
  "$PYTHON_BIN" -m json.tool "$PACKAGE_DIR/final-selection.template.json" >/dev/null
}

require_execution_ready() {
  [[ "$(manifest_value execution_readiness.ready)" == "true" ]] || die "immutable manifest is documentation-only: module CLI capabilities are not approved; do not train"
}

verify_git_identity() {
  [[ "$(git -C "$ROOT" branch --show-current)" == "$(manifest_value code_identity.required_branch_on_training_machine)" ]] || die "training checkout must be on main"
  local minimum
  minimum="$(manifest_value code_identity.minimum_ancestor_revision)"
  git -C "$ROOT" merge-base --is-ancestor "$minimum" HEAD || die "required minimum revision is not an ancestor"
  [[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=normal)" ]] || die "Git worktree is not clean"
  "$PYTHON_BIN" - "$MANIFEST" "$ROOT" <<'PY'
import json
import pathlib
import subprocess
import sys

manifest = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
root = sys.argv[2]
for path, expected in manifest["code_identity"]["locked_git_objects"].items():
    actual = subprocess.check_output(
        ["git", "-C", root, "rev-parse", f"HEAD:{path}"], text=True
    ).strip()
    if actual != expected:
        raise SystemExit(f"locked Git object mismatch: {path}: {actual} != {expected}")
PY
}

verify_resource_file() {
  local path="$1" expected_bytes="$2" expected_sha="$3"
  [[ -f "$path" ]] || die "missing resource file: $path"
  [[ "$(stat -c '%s' "$path")" == "$expected_bytes" ]] || die "resource byte-size mismatch: $path"
  [[ "$(sha256_of "$path")" == "$expected_sha" ]] || die "resource SHA256 mismatch: $path"
}

verify_resources() {
  [[ -d "$DATA_ROOT" && ! -w "$DATA_ROOT" ]] || die "dataset must be mounted read-only at $DATA_ROOT"
  [[ -d "$BASE_MODEL" && ! -w "$BASE_MODEL" ]] || die "base model must be mounted read-only at $BASE_MODEL"
  [[ -d "$BASELINE_ADAPTER" && ! -w "$BASELINE_ADAPTER" ]] || die "baseline adapter must be mounted read-only"
  verify_resource_file "$DATA_ROOT/LevirCCcaptions.json" 9232677 8c8c3f494867b796306b98713e16ff72cbae1cf4a0a0c36931da16af9602daed
  verify_resource_file "$BASELINE_ADAPTER/adapter_model.safetensors" 295494816 94edbb3700fe024dae8da8a8863ccf63421abd46d971815e285bf0fb46228315
  verify_resource_file "$BASELINE_ADAPTER/adapter_config.json" 1107 921734558057d5bf25114dd0adcca89863a141acd614ffc6627312cfb8eb0509
  verify_resource_file "$BASE_MODEL/config.json" 1196 422adefa19e62dd175961cec85bc0400344fe5bf9b22bd1182e05aaae78556e0
  verify_resource_file "$BASE_MODEL/model.safetensors.index.json" 56411 260ab9fa1418d6d6ab79daa1d9da2c47264f3b72edb4630fc799077ac67d27c6
  verify_resource_file "$BASE_MODEL/model-00001-of-00002.safetensors" 3988609112 994ac2b03f97de8bc647d0fe5eba2e4b632b3e28dc03574c29bdfc36cf47e1b9
  verify_resource_file "$BASE_MODEL/model-00002-of-00002.safetensors" 429441656 92540d8353c8d226a589a3b179bdb33851c970ee2cc2ac7ba035f79425e7b833

  local image_count image_bytes image_digest
  local image_roots=("$DATA_ROOT/images/train" "$DATA_ROOT/images/val")
  image_count="$(find "${image_roots[@]}" -type f \( -path '*/A/*' -o -path '*/B/*' \) | wc -l | tr -d ' ')"
  image_bytes="$(find "${image_roots[@]}" -type f \( -path '*/A/*' -o -path '*/B/*' \) -printf '%s\n' | awk '{s+=$1} END {printf "%.0f",s}')"
  [[ "$image_count" == "16296" ]] || die "train/val image file count mismatch: $image_count"
  [[ "$image_bytes" == "2313176193" ]] || die "train/val image byte total mismatch: $image_bytes"
  image_digest="$(
    find "${image_roots[@]}" -type f \( -path '*/A/*' -o -path '*/B/*' \) -print0 |
      LC_ALL=C sort -z |
      while IFS= read -r -d '' file; do
        rel="${file#"$DATA_ROOT/"}"
        printf '%s  %s\n' "$(sha256_of "$file")" "$rel"
      done |
      sha256sum | awk '{print $1}'
  )"
  [[ "$image_digest" == "6b07e428085621cad03270c7224510e76a9de2549933f95c9aa835014f2abe8b" ]] || die "train/val image tree digest mismatch"

  local model_count model_bytes model_digest
  model_count="$(find "$BASE_MODEL" -type f | wc -l | tr -d ' ')"
  model_bytes="$(find "$BASE_MODEL" -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f",s}')"
  [[ "$model_count" == "14" ]] || die "base-model file count mismatch: $model_count"
  [[ "$model_bytes" == "4429621458" ]] || die "base-model byte total mismatch: $model_bytes"
  model_digest="$(
    find "$BASE_MODEL" -type f -print0 |
      LC_ALL=C sort -z |
      while IFS= read -r -d '' file; do
        rel="${file#"$BASE_MODEL/"}"
        printf '%s  %s\n' "$(sha256_of "$file")" "$rel"
      done |
      sha256sum | awk '{print $1}'
  )"
  [[ "$model_digest" == "74f6c8f73a47ac887659ec9be15499609f50f3a5e2c4f5a4caff84f59759815b" ]] || die "base-model tree digest mismatch"
}

verify_gpu() {
  local gpu_count gpu_name memory_total
  gpu_count="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
  [[ "$gpu_count" == "1" ]] || die "exactly one visible GPU is required"
  gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
  [[ "$gpu_name" == *"RTX 4090"* ]] || die "RTX 4090 or 4090D required; found $gpu_name"
  memory_total="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  (( memory_total >= 23500 )) || die "GPU memory below 23500 MiB"
}

verify_cli_contract() {
  local train_help eval_help
  train_help="$("$PYTHON_BIN" -m modules.change_captioning.scripts.train --help)"
  eval_help="$("$PYTHON_BIN" -m modules.change_captioning.scripts.evaluate --help)"
  for flag in --prepare-round2 --fit-output --dev-output --language --split-seed --augmentation-seed --model-seed --changed-pair-weight --eval-jsonl --early-stopping-patience --max-caption-tokens; do
    grep -Fq -- "$flag" <<<"$train_help" || die "training CLI missing required capability: $flag"
  done
  for flag in --generate-predictions --split --manifest --base-model --require-complete --expected-samples --stratify-field; do
    grep -Fq -- "$flag" <<<"$eval_help" || die "evaluation CLI missing required capability: $flag"
  done
}

initialize_output() {
  local allowed actual marker manifest_sha
  allowed="$(realpath -m "$ROOT/modules/change_captioning/outputs/round2")"
  actual="$(realpath -m "$OUTPUT_ROOT")"
  [[ "$actual" == "$allowed"/* ]] || die "OUTPUT_ROOT must be below modules/change_captioning/outputs/round2"
  manifest_sha="$(sha256_of "$MANIFEST")"
  if [[ ! -e "$OUTPUT_ROOT" ]]; then
    mkdir -p "$OUTPUT_ROOT"
    printf '%s\n' "$manifest_sha" >"$OUTPUT_ROOT/.round2_manifest_sha256"
  fi
  [[ -d "$OUTPUT_ROOT" && -w "$OUTPUT_ROOT" ]] || die "OUTPUT_ROOT must be writable"
  marker="$OUTPUT_ROOT/.round2_manifest_sha256"
  [[ -f "$marker" && "$(tr -d '\r\n' <"$marker")" == "$manifest_sha" ]] || die "OUTPUT_ROOT belongs to another manifest"
  local free_kib
  free_kib="$(df -Pk "$OUTPUT_ROOT" | awk 'NR==2 {print $4}')"
  (( free_kib >= 80 * 1024 * 1024 )) || die "OUTPUT_ROOT has less than 80 GiB free"
  export HF_HOME="$OUTPUT_ROOT/cache/huggingface"
  export TRANSFORMERS_CACHE="$OUTPUT_ROOT/cache/transformers"
  export TORCH_HOME="$OUTPUT_ROOT/cache/torch"
  export XDG_CACHE_HOME="$OUTPUT_ROOT/cache/xdg"
  export TMPDIR="$OUTPUT_ROOT/tmp"
  mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
}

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
  sha256sum "$MANIFEST" >"$dir/immutable-manifest.sha256"
  (cd "$PACKAGE_DIR" && sha256sum -c SHA256SUMS) >"$dir/package_sha256_check.txt"
  "$PYTHON_BIN" --version >"$dir/environment.txt" 2>&1
  "$PYTHON_BIN" -m pip check >>"$dir/environment.txt" 2>&1
  "$PYTHON_BIN" -m pip freeze >"$dir/pip-freeze.txt"
  "$PYTHON_BIN" - >"$dir/runtime-versions.json" <<'PY'
import importlib
import json

versions = {}
for name in ("torch", "transformers", "peft", "bitsandbytes", "PIL"):
    module = importlib.import_module(name)
    versions[name] = getattr(module, "__version__", "unknown")
import torch
versions["torch_cuda"] = torch.version.cuda
versions["cudnn"] = torch.backends.cudnn.version()
print(json.dumps(versions, indent=2, sort_keys=True))
PY
  cat >"$dir/resource_sha256_check.txt" <<'EOF'
verified: annotation, baseline adapter, full base-model tree, and train/val A/B image tree
test image files were not opened or hashed
EOF
  nvidia-smi >"$dir/nvidia_smi_start.txt"
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"$dir/completed_at_utc.txt"
  "$PYTHON_BIN" - >"$dir/stage_result.json" <<'PY'
import json
print(json.dumps({"stage": "preflight", "status": "completed"}, indent=2))
PY
}

preflight() {
  CURRENT_STAGE="preflight"
  require_env
  verify_package
  require_execution_ready
  verify_git_identity
  verify_cli_contract
  verify_resources
  verify_gpu
  initialize_output
  capture_preflight_evidence
  printf 'preflight passed\n'
}

require_preflight_marker() {
  preflight
  [[ -f "$OUTPUT_ROOT/evidence/preflight/git_revision.txt" ]] || die "preflight evidence missing"
}

begin_stage() {
  CURRENT_STAGE="$1"
  CURRENT_EVIDENCE="$OUTPUT_ROOT/evidence/$1"
  [[ ! -e "$CURRENT_EVIDENCE" ]] || die "stage evidence already exists: $CURRENT_EVIDENCE"
  mkdir -p "$CURRENT_EVIDENCE"
  git -C "$ROOT" rev-parse HEAD >"$CURRENT_EVIDENCE/git_revision.txt"
  git -C "$ROOT" status --porcelain >"$CURRENT_EVIDENCE/git_status.txt"
  cp "$MANIFEST" "$CURRENT_EVIDENCE/immutable-manifest.json"
  sha256sum "$MANIFEST" >"$CURRENT_EVIDENCE/immutable-manifest.sha256"
  cp "$OUTPUT_ROOT/evidence/preflight/runtime-versions.json" "$CURRENT_EVIDENCE/runtime-versions.json"
  printf '%q %q\n' "$PACKAGE_DIR/run_round2.sh" "$CURRENT_STAGE" >"$CURRENT_EVIDENCE/command.txt"
  "$PYTHON_BIN" - "$MANIFEST" "$CURRENT_STAGE" >"$CURRENT_EVIDENCE/config_snapshot.json" <<'PY'
import json
import pathlib
import sys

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
  nvidia-smi >"$CURRENT_EVIDENCE/nvidia_smi_start.txt"
}

start_monitor() {
  local target="$1" limit_file="$2"
  (
    trap 'printf "monitor failure\n" >"$limit_file"; kill -TERM -- "-$WORKLOAD_PID" 2>/dev/null || true' ERR
    while true; do
      nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits
      memory="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
      if (( memory > 22528 )); then
        printf 'GPU memory limit exceeded: %s MiB\n' "$memory" >&2
        printf '%s\n' "$memory" >"$limit_file"
        kill -TERM -- "-$WORKLOAD_PID" 2>/dev/null || true
        exit 0
      fi
      sleep 1
    done
  ) >"$target" 2>&1 &
  MONITOR_PID=$!
}

run_monitored() {
  local samples="$1" log="$2"
  shift 2
  local limit_file="${samples}.memory-limit-exceeded"
  rm -f "$limit_file"
  setsid "$@" > >(tee "$log") 2>&1 &
  WORKLOAD_PID=$!
  start_monitor "$samples" "$limit_file"
  local status=0
  if wait "$WORKLOAD_PID"; then
    status=0
  else
    status=$?
  fi
  WORKLOAD_PID=""
  stop_monitor
  if [[ -f "$limit_file" ]]; then
    die "GPU monitor stopped workload process group: $(tr -d '\r\n' <"$limit_file")"
  fi
  return "$status"
}

finish_stage() {
  stop_monitor
  nvidia-smi >"$CURRENT_EVIDENCE/nvidia_smi_end.txt"
  git -C "$ROOT" status --porcelain >"$CURRENT_EVIDENCE/git_status_postflight.txt"
  local completed snapshot temp_snapshot
  completed="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
  printf '%s\n' "$completed" >"$CURRENT_EVIDENCE/completed_at_utc.txt"
  "$PYTHON_BIN" - "$CURRENT_STAGE" "$completed" >"$CURRENT_EVIDENCE/stage_result.json" <<'PY'
import json
import sys

print(json.dumps({
    "stage": sys.argv[1],
    "status": "completed",
    "completed_at_utc": sys.argv[2],
    "not_applicable_evidence": [
        "selection_snapshot.json when the stage has no preceding human gate",
        "checkpoint_sha256.txt when the stage does not create a checkpoint",
    ],
}, indent=2))
PY
  snapshot="$CURRENT_EVIDENCE/output_sha256_snapshot.txt"
  temp_snapshot="$(mktemp "$OUTPUT_ROOT/.output-sha256.XXXXXX")"
  find "$OUTPUT_ROOT" -type f ! -path "$snapshot" ! -path "$temp_snapshot" -print0 |
    LC_ALL=C sort -z | xargs -0 sha256sum >"$temp_snapshot"
  mv "$temp_snapshot" "$snapshot"
  CURRENT_EVIDENCE=""
}

validate_selection() {
  local filename="$1" expected_type="$2" prior_stage="$3"
  "$PYTHON_BIN" - "$APPROVAL_ROOT/$filename" "$MANIFEST" "$expected_type" \
    "$OUTPUT_ROOT" "$prior_stage" <<'PY'
from datetime import datetime
import hashlib
import json
import pathlib
import sys

selection_path, manifest_path = map(pathlib.Path, sys.argv[1:3])
expected_type, output_root, prior_stage = sys.argv[3:6]
output_root = pathlib.Path(output_root).resolve()
completed_path = output_root / "evidence" / prior_stage / "completed_at_utc.txt"
if not selection_path.is_file():
    raise SystemExit(f"selection file is missing: {selection_path}")
if not completed_path.is_file():
    raise SystemExit(f"prior stage is incomplete: {prior_stage}")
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
if not payload.get("approved_by") or not payload.get("approved_at_utc"):
    raise SystemExit("selection lacks human identity/time")
def parse_utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        raise ValueError("timestamp lacks timezone")
    return parsed
try:
    approved_at = parse_utc(payload["approved_at_utc"])
    completed_at = parse_utc(completed_path.read_text(encoding="utf-8").strip())
except (TypeError, ValueError) as exc:
    raise SystemExit(f"invalid selection/prior-stage timestamp: {exc}") from exc
if approved_at <= completed_at:
    raise SystemExit("selection approval must be later than prior-stage completion")
if selection_path.stat().st_mtime <= completed_path.stat().st_mtime:
    raise SystemExit("selection file must be created after prior-stage completion")
evidence_paths = payload.get("evidence_paths")
if not isinstance(evidence_paths, list) or not evidence_paths:
    raise SystemExit("selection lacks evidence_paths")
phase_by_type = {
    "capacity-selection": "capacity",
    "hyperparameter-selection": "learning-rate",
    "checkpoint-selection": "final",
}
allowed_roots = [
    (output_root / "evidence" / prior_stage).resolve(),
    (output_root / "runs" / phase_by_type[expected_type]).resolve(),
]
for raw_path in evidence_paths:
    candidate = pathlib.Path(raw_path)
    candidate = candidate if candidate.is_absolute() else output_root / candidate
    candidate = candidate.resolve()
    if not candidate.exists():
        raise SystemExit(f"selection evidence path does not exist: {raw_path}")
    if not any(candidate == root or root in candidate.parents for root in allowed_roots):
        raise SystemExit(f"selection evidence is outside the prior stage: {raw_path}")
PY
}

snapshot_selection() {
  local filename="$1"
  cp "$APPROVAL_ROOT/$filename" "$CURRENT_EVIDENCE/selection_snapshot.json"
  sha256sum "$CURRENT_EVIDENCE/selection_snapshot.json" >"$CURRENT_EVIDENCE/selection_snapshot.sha256"
}

selection_field() {
  local path="$1" expected_type="$2" field="$3"
  "$PYTHON_BIN" - "$path" "$MANIFEST" "$expected_type" "$field" <<'PY'
import hashlib
import json
import pathlib
import sys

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

validate_prepared_split() {
  "$PYTHON_BIN" - "$OUTPUT_ROOT/prepared/fit.jsonl" "$OUTPUT_ROOT/prepared/dev.jsonl" \
    >"$OUTPUT_ROOT/prepared/leakage-check.json" <<'PY'
from collections import Counter, defaultdict
import hashlib
import json
import pathlib
import sys

def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

fit_path, dev_path = map(pathlib.Path, sys.argv[1:3])
fit, dev = load(fit_path), load(dev_path)
result = {}
expected = {
    "fit": {"pairs": 6133, "captions": 30665, "changed": 3066, "no_change": 3067},
    "dev": {"pairs": 682, "captions": 3410, "changed": 341, "no_change": 341},
}
ids_by_split = {}
for name, rows in (("fit", fit), ("dev", dev)):
    ids = {str(row["id"]) for row in rows}
    ids_by_split[name] = ids
    captions = Counter(str(row["id"]) for row in rows)
    flags = defaultdict(set)
    for row in rows:
        flags[str(row["id"])].add(row.get("changeflag"))
        if row.get("source_split") != "train":
            raise SystemExit(f"{name} contains non-train source_split")
        if "/images/train/" not in row["image_t1"].replace("\\", "/"):
            raise SystemExit(f"{name} image_t1 is outside train")
        if "/images/train/" not in row["image_t2"].replace("\\", "/"):
            raise SystemExit(f"{name} image_t2 is outside train")
    if any(count != 5 for count in captions.values()):
        raise SystemExit(f"{name} does not contain exactly five captions per pair")
    if any(len(values) != 1 or next(iter(values)) not in (0, 1) for values in flags.values()):
        raise SystemExit(f"{name} has inconsistent changeflag values")
    changed = sum(next(iter(values)) == 1 for values in flags.values())
    actual = {
        "pairs": len(ids),
        "captions": len(rows),
        "changed": changed,
        "no_change": len(ids) - changed,
    }
    if actual != expected[name]:
        raise SystemExit(f"{name} count mismatch: {actual} != {expected[name]}")
    result[name] = actual
if ids_by_split["fit"] & ids_by_split["dev"]:
    raise SystemExit("fit/dev pair leakage detected")
result["fit_dev_overlap"] = 0
result["official_val_test_rows"] = 0
result["sha256"] = {
    "fit": hashlib.sha256(fit_path.read_bytes()).hexdigest(),
    "dev": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
}
print(json.dumps(result, indent=2, sort_keys=True))
PY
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

run_candidate() {
  local phase="$1" candidate="$2" rank="$3" alpha="$4" targets="$5" lr="$6" seed="$7" epochs="$8"
  local run_dir="$OUTPUT_ROOT/runs/$phase/$candidate/seed-$seed"
  [[ ! -e "$run_dir" ]] || die "candidate output already exists: $run_dir"
  mkdir -p "$run_dir"
  printf '%q ' "$PYTHON_BIN" -m modules.change_captioning.scripts.train --train-jsonl "$OUTPUT_ROOT/prepared/fit.jsonl" --eval-jsonl "$OUTPUT_ROOT/prepared/dev.jsonl" --base-model "$BASE_MODEL" --output "$run_dir/adapter" --language en --lora-r "$rank" --lora-alpha "$alpha" --lora-target-modules "$targets" --learning-rate "$lr" --epochs "$epochs" --batch-size 1 --gradient-accumulation-steps 4 --use-4bit --precision bf16 --split-seed 20260710 --augmentation-seed 3407 --model-seed "$seed" --changed-pair-weight 1.5 --early-stopping-patience 1 --max-caption-tokens 150 >"$run_dir/command.txt"
  printf '\n' >>"$run_dir/command.txt"
  cat "$run_dir/command.txt" >>"$CURRENT_EVIDENCE/command.txt"
  "$PYTHON_BIN" -m modules.change_captioning.scripts.train --dry-run \
    --train-jsonl "$OUTPUT_ROOT/prepared/fit.jsonl" --eval-jsonl "$OUTPUT_ROOT/prepared/dev.jsonl" \
    --base-model "$BASE_MODEL" --output "$run_dir/adapter" --language en \
    --lora-r "$rank" --lora-alpha "$alpha" --lora-target-modules "$targets" \
    --learning-rate "$lr" --epochs "$epochs" --batch-size 1 --gradient-accumulation-steps 4 \
    --use-4bit --precision bf16 --split-seed 20260710 --augmentation-seed 3407 \
    --model-seed "$seed" --changed-pair-weight 1.5 --early-stopping-patience 1 \
    --max-caption-tokens 150 >"$run_dir/config_snapshot.json"
  run_monitored "$run_dir/gpu_train_samples.csv" "$run_dir/train.log" \
    "$PYTHON_BIN" -m modules.change_captioning.scripts.train \
    --train-jsonl "$OUTPUT_ROOT/prepared/fit.jsonl" --eval-jsonl "$OUTPUT_ROOT/prepared/dev.jsonl" \
    --base-model "$BASE_MODEL" --output "$run_dir/adapter" --language en \
    --lora-r "$rank" --lora-alpha "$alpha" --lora-target-modules "$targets" \
    --learning-rate "$lr" --epochs "$epochs" --batch-size 1 --gradient-accumulation-steps 4 \
    --use-4bit --precision bf16 --split-seed 20260710 --augmentation-seed 3407 \
    --model-seed "$seed" --changed-pair-weight 1.5 --early-stopping-patience 1 \
    --max-caption-tokens 150
  find "$run_dir/adapter" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >"$run_dir/checkpoint_sha256.txt"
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
}

capacity_screen() {
  require_preflight_marker
  require_stage_complete "prepare-and-baseline"
  begin_stage "capacity-screen"
  run_candidate capacity attn-r16 16 32 q_proj,k_proj,v_proj,o_proj 0.0001 42 1
  run_candidate capacity attn-r32 32 64 q_proj,k_proj,v_proj,o_proj 0.0001 42 1
  run_candidate capacity attn-r64 64 128 q_proj,k_proj,v_proj,o_proj 0.0001 42 1
  run_candidate capacity legacy-r64-all 64 128 q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj 0.0001 42 1
  finish_stage
}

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

learning_rate_screen() {
  require_preflight_marker
  require_stage_complete "capacity-screen"
  validate_selection capacity-selection.json capacity-selection capacity-screen
  begin_stage "learning-rate-screen"
  snapshot_selection capacity-selection.json
  local capacity rank alpha targets
  capacity="$(selection_field "$CURRENT_EVIDENCE/selection_snapshot.json" capacity-selection capacity_id)"
  IFS=$'\t' read -r rank alpha targets <<<"$(capacity_params "$capacity")"
  run_candidate learning-rate "$capacity-lr-5e-5" "$rank" "$alpha" "$targets" 0.00005 42 1
  run_candidate learning-rate "$capacity-lr-1e-4" "$rank" "$alpha" "$targets" 0.0001 42 1
  run_candidate learning-rate "$capacity-lr-2e-4" "$rank" "$alpha" "$targets" 0.0002 42 1
  finish_stage
}

three_seed_final_training() {
  require_preflight_marker
  require_stage_complete "learning-rate-screen"
  validate_selection hyperparameter-selection.json hyperparameter-selection learning-rate-screen
  begin_stage "three-seed-final-training"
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
  finish_stage
}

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

evidence_freeze() {
  require_preflight_marker
  require_stage_complete "selected-checkpoint-full-val"
  begin_stage "evidence-freeze"
  find "$OUTPUT_ROOT" -type f ! -path "$CURRENT_EVIDENCE/*" -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >"$CURRENT_EVIDENCE/final-output-sha256.txt"
  finish_stage
  chmod -R a-w "$OUTPUT_ROOT/evidence" 2>/dev/null || true
}

usage() {
  cat <<'EOF'
Usage:
  run_round2.sh preflight
  run_round2.sh prepare-and-baseline
  run_round2.sh capacity-screen
  run_round2.sh learning-rate-screen
  run_round2.sh three-seed-final-training
  run_round2.sh selected-checkpoint-full-val
  run_round2.sh evidence-freeze
EOF
}

[[ $# -eq 1 ]] || { usage; exit 2; }
case "$1" in
  preflight) preflight ;;
  prepare-and-baseline) prepare_and_baseline ;;
  capacity-screen) capacity_screen ;;
  learning-rate-screen) learning_rate_screen ;;
  three-seed-final-training) three_seed_final_training ;;
  selected-checkpoint-full-val) selected_checkpoint_full_val ;;
  evidence-freeze) evidence_freeze ;;
  *) usage; exit 2 ;;
esac
