#!/usr/bin/env bash
set -euo pipefail

PROPERTIES="${PROPERTIES:-alpha homo lumo gap mu Cv}"
TASK="${TASK:-edm}"
CUDA_ID="${CUDA_ID:-2}"
BATCH_SIZE="${BATCH_SIZE:-100}"
ITERATIONS="${ITERATIONS:-100}"
RANDOM_SEEDS="${RANDOM_SEEDS:-42 43 44 45 46}"

EXP_NAME_PREFIX="${EXP_NAME_PREFIX:-eval_edm_qm9_cond_}"
EXP_NAME_SUFFIX="${EXP_NAME_SUFFIX:-_plain}"
GENERATORS_ROOT="${GENERATORS_ROOT:-outputs}"
GENERATOR_EXP_PREFIX="${GENERATOR_EXP_PREFIX:-edm_qm9_cond_}"
GENERATOR_EXP_SUFFIX="${GENERATOR_EXP_SUFFIX:-_plain}"
CLASSIFIERS_ROOT="${CLASSIFIERS_ROOT:-qm9/property_prediction/outputs}"

LOAD_EPOCH="${LOAD_EPOCH:-}"
DEBUG_BREAK="${DEBUG_BREAK:-}"
LOG_INTERVAL="${LOG_INTERVAL:-}"
NO_CUDA="${NO_CUDA:-False}"

read -r -a PROPERTY_ARGS <<< "${PROPERTIES}"
read -r -a RANDOM_SEED_ARGS <<< "${RANDOM_SEEDS}"

EXTRA_ARGS=()
if [[ -n "${LOAD_EPOCH}" ]]; then
  EXTRA_ARGS+=(--load_epoch "${LOAD_EPOCH}")
fi
if [[ -n "${DEBUG_BREAK}" ]]; then
  EXTRA_ARGS+=(--debug_break "${DEBUG_BREAK}")
fi
if [[ -n "${LOG_INTERVAL}" ]]; then
  EXTRA_ARGS+=(--log_interval "${LOG_INTERVAL}")
fi
if [[ "${NO_CUDA}" == "True" || "${NO_CUDA}" == "true" || "${NO_CUDA}" == "1" ]]; then
  EXTRA_ARGS+=(--no-cuda)
fi

for PROPERTY in "${PROPERTY_ARGS[@]}"; do
  EXP_NAME="${EXP_NAME_PREFIX}${PROPERTY}${EXP_NAME_SUFFIX}"
  GENERATORS_PATH="${GENERATORS_ROOT}/${GENERATOR_EXP_PREFIX}${PROPERTY}${GENERATOR_EXP_SUFFIX}"
  CLASSIFIERS_PATH="${CLASSIFIERS_ROOT}/exp_class_${PROPERTY}"

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Evaluating ${PROPERTY}"
  echo "  exp_name: ${EXP_NAME}"
  echo "  generators_path: ${GENERATORS_PATH}"
  echo "  classifiers_path: ${CLASSIFIERS_PATH}"

  python eval_conditional_qm9.py \
    --exp_name "${EXP_NAME}" \
    --generators_path "${GENERATORS_PATH}" \
    --classifiers_path "${CLASSIFIERS_PATH}" \
    --property "${PROPERTY}" \
    --task "${TASK}" \
    --batch_size "${BATCH_SIZE}" \
    --iterations "${ITERATIONS}" \
    --cuda_id "${CUDA_ID}" \
    --random_seed "${RANDOM_SEED_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
done
