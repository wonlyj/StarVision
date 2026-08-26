#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'
umask 077

: "${DATA_MANIFEST:?set DATA_MANIFEST}"
: "${DATA_ROOT:?set DATA_ROOT}"
: "${BASE_MODEL:?set BASE_MODEL}"
: "${RUN_OUTPUT_DIR:?set RUN_OUTPUT_DIR outside the repository}"
: "${LICENSE_APPROVAL_FILE:?set LICENSE_APPROVAL_FILE}"
: "${EVAL_REFERENCES:?set EVAL_REFERENCES}"
: "${EVAL_PREDICTIONS:?set EVAL_PREDICTIONS}"
: "${RESOURCE_REPORT:?set RESOURCE_REPORT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(git -C "${PACKAGE_DIR}" rev-parse --show-toplevel)"
CONFIG="${PACKAGE_DIR}/round1.yaml"
R0_DIR="${RUN_OUTPUT_DIR}/r0"
R1_DIR="${RUN_OUTPUT_DIR}/r1"
R2_DIR="${RUN_OUTPUT_DIR}/r2/lora_adapter"
EVAL_DIR="${RUN_OUTPUT_DIR}/evaluation"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

[[ -f "${DATA_MANIFEST}" ]] || die "DATA_MANIFEST not found"
[[ -d "${DATA_ROOT}" ]] || die "DATA_ROOT not found"
[[ -e "${BASE_MODEL}" ]] || die "BASE_MODEL not found"
[[ -f "${LICENSE_APPROVAL_FILE}" ]] || die "LICENSE_APPROVAL_FILE not found"
mkdir -p "${RUN_OUTPUT_DIR}"
RUN_OUTPUT_DIR="$(cd "${RUN_OUTPUT_DIR}" && pwd -P)"
case "${RUN_OUTPUT_DIR}" in
  "${ROOT}"|"${ROOT}"/*) die "RUN_OUTPUT_DIR must be outside the repository" ;;
esac
mkdir -p "${R0_DIR}" "${R1_DIR}" "${R2_DIR}" "${EVAL_DIR}"

"${PYTHON_BIN}" - "${LICENSE_APPROVAL_FILE}" <<'PY'
import json, pathlib, sys
value = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if value.get("approved") is not True or not value.get("approved_by") or not value.get("approved_at"):
    raise SystemExit("license approval gate failed")
PY

"${PYTHON_BIN}" -m modules.disaster_assessment.scripts.prepare_data \
  --input "${DATA_MANIFEST}" \
  --data-root "${DATA_ROOT}" \
  --output-dir "${R0_DIR}" \
  --seed 20260826 \
  --dev-fraction 0.15 \
  --test-fraction 0.15 \
  --require-affected-supervision \
  --require-damage-supervision \
  >"${R0_DIR}/audit.stdout.json"

"${PYTHON_BIN}" - "${R0_DIR}/audit.json" <<'PY'
import json, pathlib, sys
value = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if value.get("release_decision") is not True:
    raise SystemExit("R0 release_decision is false")
PY

"${PYTHON_BIN}" -m modules.disaster_assessment.scripts.train \
  --stage heads \
  --manifest "${R0_DIR}/train.jsonl" \
  --data-root "${DATA_ROOT}" \
  --cache-dir "${R1_DIR}/token-cache" \
  --base-model "${BASE_MODEL}" \
  --output "${RUN_OUTPUT_DIR}" \
  --epochs 3 \
  --batch-size 1 \
  --gradient-accumulation 4 \
  --learning-rate 0.0002 \
  --seed 17 \
  --precision bf16

"${PYTHON_BIN}" -m modules.disaster_assessment.scripts.train \
  --stage lora \
  --manifest "${R0_DIR}/train.jsonl" \
  --data-root "${DATA_ROOT}" \
  --cache-dir "${R1_DIR}/token-cache" \
  --base-model "${BASE_MODEL}" \
  --output "${R2_DIR}" \
  --epochs 3 \
  --batch-size 1 \
  --gradient-accumulation 4 \
  --learning-rate 0.0002 \
  --lora-r 32 \
  --lora-alpha 64 \
  --use-4bit \
  --seed 17 \
  --precision bf16

[[ -f "${EVAL_REFERENCES}" ]] || die "EVAL_REFERENCES not found"
[[ -f "${EVAL_PREDICTIONS}" ]] || die "EVAL_PREDICTIONS not found"
[[ -f "${RESOURCE_REPORT}" ]] || die "RESOURCE_REPORT not found"
"${PYTHON_BIN}" -m modules.disaster_assessment.scripts.evaluate \
  --references "${EVAL_REFERENCES}" \
  --predictions "${EVAL_PREDICTIONS}" \
  --config "${CONFIG}" \
  --resource-report "${RESOURCE_REPORT}" \
  --output "${RUN_OUTPUT_DIR}/evaluation/metrics.json"
