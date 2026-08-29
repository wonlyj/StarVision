#!/usr/bin/env bash
set -Eeuo pipefail

: "${DATA_ROOT:?set DATA_ROOT}"
: "${RSCC_JSONL:?set RSCC_JSONL}"
: "${BASE_MODEL:?set BASE_MODEL}"
: "${RUN_OUTPUT_DIR:?set RUN_OUTPUT_DIR}"
: "${LICENSE_APPROVAL_FILE:?set LICENSE_APPROVAL_FILE}"
: "${APPROVAL_ROOT:?set APPROVAL_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPOSITORY_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd -P)"
MANIFEST="${SCRIPT_DIR}/immutable-manifest.json"
SEARCH_SPACE="${SCRIPT_DIR}/search-space.yaml"
CONTROLS="modules.disaster_assessment.scripts.round2_controls"

cd "${REPOSITORY_ROOT}"
"${PYTHON_BIN}" -m "${CONTROLS}" --verify-checksums "${SCRIPT_DIR}/SHA256SUMS"

require_stage() {
  [[ -f "${RUN_OUTPUT_DIR}/evidence/$1/completed" ]] || {
    echo "required stage is incomplete: $1" >&2
    exit 2
  }
}

complete_stage() {
  mkdir -p "${RUN_OUTPUT_DIR}/evidence/$1"
  date -u +%Y-%m-%dT%H:%M:%SZ > "${RUN_OUTPUT_DIR}/evidence/$1/completed"
}

selection_field() {
  "${PYTHON_BIN}" -m "${CONTROLS}" \
    --approval "${APPROVAL_ROOT}/$1" \
    --selection-type "$2" \
    --manifest "${MANIFEST}" \
    --search-space "${SEARCH_SPACE}" \
    --output-root "${RUN_OUTPUT_DIR}" \
    --field "$3"
}

output_path() {
  local selected="$1"
  if [[ "${selected}" =~ ^[A-Za-z]:[/\\] || "${selected}" = /* ]]; then
    printf '%s\n' "${selected}"
  else
    printf '%s\n' "${RUN_OUTPUT_DIR}/${selected}"
  fi
}

preflight() {
  "${PYTHON_BIN}" "${SCRIPT_DIR}/preflight.py" \
    --data-root "${DATA_ROOT}" \
    --base-model "${BASE_MODEL}" \
    --output-dir "${RUN_OUTPUT_DIR}" \
    --repository-root "${REPOSITORY_ROOT}" \
    --license-approval-file "${LICENSE_APPROVAL_FILE}"
  mkdir -p "${RUN_OUTPUT_DIR}"
  complete_stage preflight
}

r0_prepare() {
  require_stage preflight
  "${PYTHON_BIN}" -m modules.disaster_assessment.scripts.prepare_ebd_data \
    --data-root "${DATA_ROOT}" --rscc-jsonl "${RSCC_JSONL}" \
    --output-dir "${RUN_OUTPUT_DIR}/r0/raw"
  "${PYTHON_BIN}" -m modules.disaster_assessment.scripts.prepare_data \
    --input "${RUN_OUTPUT_DIR}/r0/raw/manifest.jsonl" --data-root "${DATA_ROOT}" \
    --output-dir "${RUN_OUTPUT_DIR}/r0/splits" --seed 20260827 \
    --require-damage-supervision
  complete_stage r0-prepare
}

run_heads_candidate() {
  local phase="$1" candidate="$2" hidden_dim="$3" learning_rate="$4" seed="$5" epochs="$6"
  local output="${RUN_OUTPUT_DIR}/runs/${phase}/${candidate}/seed-${seed}"
  "${PYTHON_BIN}" -m modules.disaster_assessment.scripts.train \
    --stage heads --ebd-only \
    --manifest "${RUN_OUTPUT_DIR}/r0/splits/train.jsonl" \
    --validation-manifest "${RUN_OUTPUT_DIR}/r0/splits/dev.jsonl" \
    --data-root "${DATA_ROOT}" \
    --cache-dir "${RUN_OUTPUT_DIR}/cache/train" \
    --validation-cache-dir "${RUN_OUTPUT_DIR}/cache/dev" \
    --base-model "${BASE_MODEL}" --output "${output}" \
    --hidden-dim "${hidden_dim}" --num-heads 4 --num-queries 4 \
    --learning-rate "${learning_rate}" --epochs "${epochs}" --batch-size 1 \
    --gradient-accumulation 4 --seed "${seed}" --precision bf16
}

capacity_screen() {
  require_stage r0-prepare
  run_heads_candidate capacity hidden-128 128 0.0001 42 1
  run_heads_candidate capacity hidden-192 192 0.0001 42 1
  run_heads_candidate capacity hidden-256 256 0.0001 42 1
  complete_stage capacity-screen
}

learning_rate_screen() {
  require_stage capacity-screen
  local candidate hidden_dim
  candidate="$(selection_field capacity-selection.json capacity-selection candidate_id)"
  hidden_dim="$(selection_field capacity-selection.json capacity-selection hidden_dim)"
  run_heads_candidate learning-rate "${candidate}-lr-5e-5" "${hidden_dim}" 0.00005 42 1
  run_heads_candidate learning-rate "${candidate}-lr-1e-4" "${hidden_dim}" 0.0001 42 1
  run_heads_candidate learning-rate "${candidate}-lr-2e-4" "${hidden_dim}" 0.0002 42 1
  complete_stage learning-rate-screen
}

three_seed_final_training() {
  require_stage learning-rate-screen
  local candidate hidden_dim learning_rate seed
  candidate="$(selection_field hyperparameter-selection.json hyperparameter-selection candidate_id)"
  hidden_dim="$(selection_field hyperparameter-selection.json hyperparameter-selection hidden_dim)"
  learning_rate="$(selection_field hyperparameter-selection.json hyperparameter-selection learning_rate)"
  for seed in 17 42 73; do
    run_heads_candidate final "${candidate}-lr-${learning_rate}" "${hidden_dim}" "${learning_rate}" "${seed}" 3
  done
  complete_stage three-seed-final-training
}

lora_final_training() {
  require_stage three-seed-final-training
  local learning_rate seed
  learning_rate="$(selection_field hyperparameter-selection.json hyperparameter-selection learning_rate)"
  for seed in 17 42 73; do
    "${PYTHON_BIN}" -m modules.disaster_assessment.scripts.train \
      --stage lora --ebd-only \
      --manifest "${RUN_OUTPUT_DIR}/r0/splits/train.jsonl" \
      --data-root "${DATA_ROOT}" --cache-dir "${RUN_OUTPUT_DIR}/cache/train" \
      --base-model "${BASE_MODEL}" --output "${RUN_OUTPUT_DIR}/runs/lora-final/seed-${seed}" \
      --learning-rate "${learning_rate}" --epochs 3 --batch-size 1 \
      --gradient-accumulation 4 --lora-r 32 --lora-alpha 64 --use-4bit \
      --seed "${seed}" --precision bf16
  done
  complete_stage lora-final-training
}

official_test() {
  require_stage lora-final-training
  local no_candidate checkpoint_raw adapter_raw checkpoint adapter
  no_candidate="$(selection_field checkpoint-selection.json checkpoint-selection no_deployment_candidate)"
  [[ "${no_candidate}" == "False" || "${no_candidate}" == "false" ]] || {
    echo "H3 selected no deployment candidate; official test is forbidden" >&2
    exit 2
  }
  checkpoint_raw="$(selection_field checkpoint-selection.json checkpoint-selection checkpoint_path)"
  adapter_raw="$(selection_field checkpoint-selection.json checkpoint-selection lora_adapter_path)"
  checkpoint="$(output_path "${checkpoint_raw}")"
  adapter="$(output_path "${adapter_raw}")"
  "${PYTHON_BIN}" -m modules.disaster_assessment.scripts.official_test \
    --test-manifest "${RUN_OUTPUT_DIR}/r0/splits/test.jsonl" \
    --data-root "${DATA_ROOT}" --base-model "${BASE_MODEL}" \
    --checkpoint "${checkpoint}" --adapter-file "${adapter}" \
    --output-dir "${RUN_OUTPUT_DIR}/official-test" --device cuda:0 --precision bf16
  "${PYTHON_BIN}" -m modules.disaster_assessment.scripts.evaluate \
    --references "${RUN_OUTPUT_DIR}/official-test/references.json" \
    --predictions "${RUN_OUTPUT_DIR}/official-test/predictions.json" \
    --resource-report "${RUN_OUTPUT_DIR}/official-test/resource-report.json" \
    --config "${SCRIPT_DIR}/round2.yaml" \
    --output "${RUN_OUTPUT_DIR}/official-test/evaluation.json"
  complete_stage official-test
}

case "${1:-}" in
  preflight) preflight ;;
  r0-prepare) r0_prepare ;;
  capacity-screen) capacity_screen ;;
  learning-rate-screen) learning_rate_screen ;;
  three-seed-final-training) three_seed_final_training ;;
  lora-final-training) lora_final_training ;;
  official-test) official_test ;;
  *)
    echo "usage: $0 {preflight|r0-prepare|capacity-screen|learning-rate-screen|three-seed-final-training|lora-final-training|official-test}" >&2
    exit 2
    ;;
esac
