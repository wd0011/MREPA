#!/usr/bin/env bash
set -euo pipefail

EDM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${EDM_DIR}/../.." && pwd)}"
GEOM_DATA_FILE="${GEOM_DATA_FILE:-${EDM_DIR}/data/geom/geom_drugs_1.npy}"
GEOLDM_DATA_FILE="${GEOLDM_DATA_FILE:-${PROJECT_ROOT}/pkgs/GeoLDM/data/geom/geom_drugs_1.npy}"
DEFAULT_NUM_WORKERS=8
DEFAULT_MASTER_PORT=29500
source "${EDM_DIR}/edm_geom_ddp_common.sh"

cd "${EDM_DIR}"
"${PYTHON_BIN:-python}" check_geom_data.py \
  --geom_data_file "${GEOM_DATA_FILE}" --compare_data_file "${GEOLDM_DATA_FILE}"
"${DDP_LAUNCH[@]}" main_geom_drugs.py \
  "${DDP_TRAIN_ARGS[@]}" \
  --exp_name "${EXP_NAME:-edm_geom_drugs_base_1conf}" \
  --model egnn_dynamics --dataset geom --geom_data_file "${GEOM_DATA_FILE}" \
  --n_epochs "${N_EPOCHS:-3000}" \
  --nf "${NF:-256}" --n_layers "${N_LAYERS:-4}" --lr "${LR:-1e-4}" \
  --diffusion_steps 1000 --diffusion_noise_schedule polynomial_2 \
  --diffusion_noise_precision 1e-5 --diffusion_loss_type l2 \
  --normalize_factors '[1,4,10]' --ema_decay 0.9999 --normalization_factor 1 \
  --test_epochs 25 --n_stability_samples 200 --visualize_every_batch 10000 \
  "$@"
