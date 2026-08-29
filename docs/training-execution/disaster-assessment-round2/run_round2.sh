#!/usr/bin/env bash
set -Eeuo pipefail

: "${DATA_ROOT:?set DATA_ROOT}"
: "${RSCC_JSONL:?set RSCC_JSONL}"
: "${BASE_MODEL:?set BASE_MODEL}"
: "${RUN_OUTPUT_DIR:?set RUN_OUTPUT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPOSITORY_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd -P)"
CONTROLS="modules.disaster_assessment.scripts.round2_controls"
SELECTOR="modules.disaster_assessment.scripts.select_candidate"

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
  "${PYTHON_BIN}" -m "${SELECTOR}" --selection-file "$1" --field "$2"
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
    --repository-root "${REPOSITORY_ROOT}"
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
  "${PYTHON_BIN}" -m "${SELECTOR}" --stage capacity \
    --candidate "${RUN_OUTPUT_DIR}/runs/capacity/hidden-128/seed-42" \
    --candidate "${RUN_OUTPUT_DIR}/runs/capacity/hidden-192/seed-42" \
    --candidate "${RUN_OUTPUT_DIR}/runs/capacity/hidden-256/seed-42" \
    --output "${RUN_OUTPUT_DIR}/selection/capacity.json"
  complete_stage capacity-screen
}

learning_rate_screen() {
  require_stage capacity-screen
  local candidate hidden_dim
  candidate="$(selection_field "${RUN_OUTPUT_DIR}/selection/capacity.json" candidate_id)"
  hidden_dim="$(selection_field "${RUN_OUTPUT_DIR}/selection/capacity.json" hidden_dim)"
  run_heads_candidate learning-rate "${candidate}-lr-5e-5" "${hidden_dim}" 0.00005 42 1
  run_heads_candidate learning-rate "${candidate}-lr-1e-4" "${hidden_dim}" 0.0001 42 1
  run_heads_candidate learning-rate "${candidate}-lr-2e-4" "${hidden_dim}" 0.0002 42 1
  "${PYTHON_BIN}" -m "${SELECTOR}" --stage learning-rate \
    --candidate "${RUN_OUTPUT_DIR}/runs/learning-rate/${candidate}-lr-5e-5/seed-42" \
    --candidate "${RUN_OUTPUT_DIR}/runs/learning-rate/${candidate}-lr-1e-4/seed-42" \
    --candidate "${RUN_OUTPUT_DIR}/runs/learning-rate/${candidate}-lr-2e-4/seed-42" \
    --output "${RUN_OUTPUT_DIR}/selection/learning-rate.json"
  complete_stage learning-rate-screen
}

three_seed_final_training() {
  require_stage learning-rate-screen
  local candidate hidden_dim learning_rate seed
  candidate="$(selection_field "${RUN_OUTPUT_DIR}/selection/learning-rate.json" candidate_id)"
  hidden_dim="$(selection_field "${RUN_OUTPUT_DIR}/selection/learning-rate.json" hidden_dim)"
  learning_rate="$(selection_field "${RUN_OUTPUT_DIR}/selection/learning-rate.json" learning_rate)"
  for seed in 17 42 73; do
    run_heads_candidate final "${candidate}-lr-${learning_rate}" "${hidden_dim}" "${learning_rate}" "${seed}" 3
  done
  "${PYTHON_BIN}" -m "${SELECTOR}" --stage final-head \
    --candidate "${RUN_OUTPUT_DIR}/runs/final/${candidate}-lr-${learning_rate}/seed-17" \
    --candidate "${RUN_OUTPUT_DIR}/runs/final/${candidate}-lr-${learning_rate}/seed-42" \
    --candidate "${RUN_OUTPUT_DIR}/runs/final/${candidate}-lr-${learning_rate}/seed-73" \
    --output "${RUN_OUTPUT_DIR}/selection/final-head.json"
  complete_stage three-seed-final-training
}

lora_final_training() {
  require_stage three-seed-final-training
  local learning_rate seed
  learning_rate="$(selection_field "${RUN_OUTPUT_DIR}/selection/learning-rate.json" learning_rate)"
  seed="$(selection_field "${RUN_OUTPUT_DIR}/selection/final-head.json" model_seed)"
  for seed in "${seed}"; do
    "${PYTHON_BIN}" -m modules.disaster_assessment.scripts.train \
      --stage lora --ebd-only \
      --manifest "${RUN_OUTPUT_DIR}/r0/splits/train.jsonl" \
      --data-root "${DATA_ROOT}" --cache-dir "${RUN_OUTPUT_DIR}/cache/train" \
      --base-model "${BASE_MODEL}" --output "${RUN_OUTPUT_DIR}/runs/lora-final/seed-${seed}" \
      --learning-rate "${learning_rate}" --epochs 3 --batch-size 1 \
      --gradient-accumulation 4 --lora-r 32 --lora-alpha 64 --use-4bit \
      --caption-quality-report "${RUN_OUTPUT_DIR}/r0/splits/train-caption-quality.json" \
      --seed "${seed}" --precision bf16
  done
  "${PYTHON_BIN}" -m "${SELECTOR}" --stage deployment \
    --final-head "${RUN_OUTPUT_DIR}/selection/final-head.json" \
    --adapter-file "${RUN_OUTPUT_DIR}/runs/lora-final/seed-${seed}/adapter_model.safetensors" \
    --output "${RUN_OUTPUT_DIR}/selection/deployment.json"
  complete_stage lora-final-training
}

official_test() {
  require_stage lora-final-training
  local checkpoint_raw adapter_raw checkpoint adapter
  checkpoint_raw="$(selection_field "${RUN_OUTPUT_DIR}/selection/deployment.json" checkpoint_path)"
  adapter_raw="$(selection_field "${RUN_OUTPUT_DIR}/selection/deployment.json" lora_adapter_path)"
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
