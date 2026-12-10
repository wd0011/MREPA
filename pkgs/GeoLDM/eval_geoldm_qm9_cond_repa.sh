#!/usr/bin/env bash
set -euo pipefail

# Evaluate REPA GeoLDM QM9 conditional-generation checkpoints.
# Environment variables can override all defaults below.

cd "$(dirname "${BASH_SOURCE[0]}")"

PROPERTIES="${PROPERTIES:-alpha homo lumo gap mu Cv}"
TASK="${TASK:-edm}"
CUDA_ID="${CUDA_ID:-2}"
BATCH_SIZE="${BATCH_SIZE:-100}"
ITERATIONS="${ITERATIONS:-100}"
RANDOM_SEEDS="${RANDOM_SEEDS:-42 43 44 45 46}"

EXP_NAME_PREFIX="${EXP_NAME_PREFIX:-eval_geoldm_qm9_cond_}"
EXP_NAME_SUFFIX="${EXP_NAME_SUFFIX:-_repa}"
GENERATORS_ROOT="${GENERATORS_ROOT:-outputs}"
GENERATOR_EXP_PREFIX="${GENERATOR_EXP_PREFIX:-exp_cond_}"
GENERATOR_EXP_SUFFIX="${GENERATOR_EXP_SUFFIX:-_repa_cls_entropy_norm}"
CLASSIFIERS_ROOT="${CLASSIFIERS_ROOT:-qm9/property_prediction/outputs}"

LOAD_EPOCH="${LOAD_EPOCH:-}"
DEBUG_BREAK="${DEBUG_BREAK:-}"
LOG_INTERVAL="${LOG_INTERVAL:-}"
NO_CUDA="${NO_CUDA:-False}"

read -r -a PROPERTY_ARGS <<< "${PROPERTIES}"
read -r -a RANDOM_SEED_ARGS <<< "${RANDOM_SEEDS}"

normalize_property() {
  local property="$1"
  case "${property}" in
    alpha|homo|lumo|gap|mu)
      PYTHON_PROPERTY="${property}"
      PATH_PROPERTY="${property}"
      ;;
    Cv|cv)
      PYTHON_PROPERTY="Cv"
      PATH_PROPERTY="cv"
      ;;
    *)
      echo "Unsupported property: ${property}" >&2
      echo "Allowed values: alpha, homo, lumo, gap, mu, Cv" >&2
      return 2
      ;;
  esac
}

for PROPERTY in "${PROPERTY_ARGS[@]}"; do
  normalize_property "${PROPERTY}"

  EXP_NAME="${EXP_NAME_PREFIX}${PATH_PROPERTY}${EXP_NAME_SUFFIX}"
  GENERATORS_PATH="${GENERATORS_ROOT}/${GENERATOR_EXP_PREFIX}${PATH_PROPERTY}${GENERATOR_EXP_SUFFIX}"
  CLASSIFIERS_PATH="${CLASSIFIERS_ROOT}/exp_class_${PATH_PROPERTY}"

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Evaluating ${PYTHON_PROPERTY}"
  echo "  exp_name: ${EXP_NAME}"
  echo "  generators_path: ${GENERATORS_PATH}"
  echo "  classifiers_path: ${CLASSIFIERS_PATH}"

  CMD=(
    python eval_conditional_qm9_for_analysis.py
    --exp_name "${EXP_NAME}"
    --generators_path "${GENERATORS_PATH}"
    --classifiers_path "${CLASSIFIERS_PATH}"
    --property "${PYTHON_PROPERTY}"
    --task "${TASK}"
    --batch_size "${BATCH_SIZE}"
    --iterations "${ITERATIONS}"
    --cuda_id "${CUDA_ID}"
    --random_seed "${RANDOM_SEED_ARGS[@]}"
  )
  if [[ -n "${LOAD_EPOCH}" ]]; then
    CMD+=(--load_epoch "${LOAD_EPOCH}")
  fi
  if [[ -n "${DEBUG_BREAK}" ]]; then
    CMD+=(--debug_break "${DEBUG_BREAK}")
  fi
  if [[ -n "${LOG_INTERVAL}" ]]; then
    CMD+=(--log_interval "${LOG_INTERVAL}")
  fi
  if [[ "${NO_CUDA}" == "True" || "${NO_CUDA}" == "true" || "${NO_CUDA}" == "1" ]]; then
    CMD+=(--no-cuda)
  fi

  "${CMD[@]}"
done
