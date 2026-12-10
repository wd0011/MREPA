#!/usr/bin/env bash
set -euo pipefail

# Reuse the copied GeoLDM train/*.npz if the preflight confirms geometry and all three targets.
EDM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${EDM_DIR}/../.." && pwd)}"
EXP_NAME="${EXP_NAME:-edm_geom_drugs_repa}"
REPA_GEOM_DATA_FILE="${REPA_GEOM_DATA_FILE:-${EDM_DIR}/data/geom/geom_drugs_1.npy}"
REPA_GEOM_ROOT="${REPA_GEOM_ROOT:-${EDM_DIR}/data/geom}"
GEOLDM_DATA_FILE="${GEOLDM_DATA_FILE:-${PROJECT_ROOT}/pkgs/GeoLDM/data/geom/geom_drugs_1.npy}"
FILTER_SIZE="${FILTER_SIZE:-}"
N_EPOCHS="${N_EPOCHS:-3000}"
NF="${NF:-256}"
N_LAYERS="${N_LAYERS:-4}"
LR="${LR:-1e-4}"
ALIGNMENT_LAYER="${ALIGNMENT_LAYER:--1}"
ALIGN_FACTOR="${ALIGN_FACTOR:-0.5}"
REPA_ALIGN_TYPES="${REPA_ALIGN_TYPES:-node edge cls}"
DEFAULT_NUM_WORKERS=4
DEFAULT_MASTER_PORT=29501
source "${EDM_DIR}/edm_geom_ddp_common.sh"

cd "${EDM_DIR}"
read -r -a REPA_ALIGN_TYPE_ARGS <<< "${REPA_ALIGN_TYPES}"
FILTER_ARGS=()
if [[ -n "${FILTER_SIZE}" ]]; then
  FILTER_ARGS=(--filter_molecule_size "${FILTER_SIZE}")
fi

"${PYTHON_BIN:-python}" check_geom_data.py \
  --geom_data_file "${REPA_GEOM_DATA_FILE}" --compare_data_file "${GEOLDM_DATA_FILE}" \
  --repa_root "${REPA_GEOM_ROOT}" ${FILTER_ARGS[@]+"${FILTER_ARGS[@]}"}

"${DDP_LAUNCH[@]}" main_geom_drugs_repa.py \
  "${DDP_TRAIN_ARGS[@]}" \
  --exp_name "${EXP_NAME}" \
  --model egnn_repa_dynamics \
  --repa_geom_data_file "${REPA_GEOM_DATA_FILE}" \
  --repa_geom_root "${REPA_GEOM_ROOT}" \
  ${FILTER_ARGS[@]+"${FILTER_ARGS[@]}"} \
  --n_epochs "${N_EPOCHS}" \
  --nf "${NF}" \
  --n_layers "${N_LAYERS}" \
  --lr "${LR}" \
  --diffusion_steps 1000 \
  --diffusion_noise_schedule polynomial_2 \
  --diffusion_noise_precision 1e-5 \
  --diffusion_loss_type l2 \
  --normalize_factors "[1,4,10]" \
  --ema_decay 0.9999 \
  --normalization_factor 1 \
  --test_epochs 25 \
  --n_stability_samples 200 \
  --visualize_every_batch 10000 \
  --alignment_layer "${ALIGNMENT_LAYER}" \
  --align_factor "${ALIGN_FACTOR}" \
  --repa_align_types "${REPA_ALIGN_TYPE_ARGS[@]}" \
  --repa_projector_dim 512 \
  --repa_node_z_dim 1536 \
  --repa_edge_z_dim 512 \
  --repa_cls_z_dim 1536 \
  --repa_entropy_weight 5e-4 \
  --repa_use_kl_to_uniform True \
  "$@"
