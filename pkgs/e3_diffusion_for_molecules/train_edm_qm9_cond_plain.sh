#!/usr/bin/env bash
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
set -euo pipefail

cd "${PROJECT_DIR:-${PROJECT_ROOT}/pkgs/e3_diffusion_for_molecules}"

GPU_ID="${GPU_ID:-0}"
DATADIR="${DATADIR:-${PROJECT_ROOT}/pkgs/e3_diffusion_for_molecules/qm9/datasets}"
CONDITIONING="${CONDITIONING:-alpha}"
CONDITIONING_SLUG="${CONDITIONING// /_}"
EXP_NAME="${EXP_NAME:-edm_qm9_cond_${CONDITIONING_SLUG}_plain}"
N_EPOCHS="${N_EPOCHS:-3000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NF="${NF:-192}"
N_LAYERS="${N_LAYERS:-9}"
LR="${LR:-1e-4}"
TEST_EPOCHS="${TEST_EPOCHS:-20}"
N_STABILITY_SAMPLES="${N_STABILITY_SAMPLES:-500}"
VISUALIZE_EVERY_BATCH="${VISUALIZE_EVERY_BATCH:-10000000}"
N_REPORT_STEPS="${N_REPORT_STEPS:-10}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEBUG_DATALOADER="${DEBUG_DATALOADER:-False}"
START_EPOCH="${START_EPOCH:-0}"
RESUME_DIR="${RESUME_DIR:-}"
RESUME_EPOCH="${RESUME_EPOCH:-}"

read -r -a CONDITIONING_ARGS <<< "${CONDITIONING}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

RESUME_PATH="${RESUME_DIR}"
RESUME_ARGS=()
if [[ -n "${RESUME_EPOCH}" ]]; then
  if [[ -z "${RESUME_DIR}" ]]; then
    RESUME_DIR="outputs/${EXP_NAME}"
  fi
  for checkpoint_file in \
    "generative_model_${RESUME_EPOCH}.npy" \
    "optim_${RESUME_EPOCH}.npy" \
    "args_${RESUME_EPOCH}.pickle"; do
    if [[ ! -f "${RESUME_DIR}/${checkpoint_file}" ]]; then
      echo "Missing checkpoint file: ${RESUME_DIR}/${checkpoint_file}" >&2
      exit 1
    fi
  done
  RESUME_PATH="${RESUME_DIR}/resume_epoch_${RESUME_EPOCH}"
  mkdir -p "${RESUME_PATH}"
  ln -sfn "../generative_model_${RESUME_EPOCH}.npy" "${RESUME_PATH}/flow.npy"
  ln -sfn "../optim_${RESUME_EPOCH}.npy" "${RESUME_PATH}/optim.npy"
  ln -sfn "../args_${RESUME_EPOCH}.pickle" "${RESUME_PATH}/args.pickle"
  if [[ -f "${RESUME_DIR}/generative_model_ema_${RESUME_EPOCH}.npy" ]]; then
    ln -sfn "../generative_model_ema_${RESUME_EPOCH}.npy" "${RESUME_PATH}/generative_model_ema.npy"
  fi
  START_EPOCH="${RESUME_EPOCH}"
fi

if [[ -n "${RESUME_PATH}" ]]; then
  RESUME_ARGS=(--resume "${RESUME_PATH}" --start_epoch "${START_EPOCH}")
fi

python main_qm9.py \
  --exp_name "${EXP_NAME}" \
  "${RESUME_ARGS[@]}" \
  --dataset qm9_second_half \
  --datadir "${DATADIR}" \
  --model egnn_dynamics \
  --probabilistic_model diffusion \
  --conditioning "${CONDITIONING_ARGS[@]}" \
  --n_epochs "${N_EPOCHS}" \
  --n_stability_samples "${N_STABILITY_SAMPLES}" \
  --diffusion_noise_schedule polynomial_2 \
  --diffusion_noise_precision 1e-5 \
  --diffusion_steps 1000 \
  --diffusion_loss_type l2 \
  --batch_size "${BATCH_SIZE}" \
  --nf "${NF}" \
  --n_layers "${N_LAYERS}" \
  --inv_sublayers 1 \
  --lr "${LR}" \
  --brute_force "False" \
  --actnorm "True" \
  --break_train_epoch "False" \
  --dp "False" \
  --condition_time "True" \
  --clip_grad "True" \
  --trace hutch \
  --tanh "True" \
  --attention "True" \
  --norm_constant 1 \
  --sin_embedding "False" \
  --ode_regularization 0.001 \
  --dequantization deterministic \
  --normalize_factors "[1,8,1]" \
  --test_epochs "${TEST_EPOCHS}" \
  --n_report_steps "${N_REPORT_STEPS}" \
  --ema_decay 0.999 \
  --visualize_every_batch "${VISUALIZE_EVERY_BATCH}" \
  --normalization_factor 1 \
  --aggregation_method sum \
  --include_charges "False" \
  --augment_noise 0 \
  --data_augmentation "False" \
  --num_workers "${NUM_WORKERS}" \
  --debug_dataloader "${DEBUG_DATALOADER}"
