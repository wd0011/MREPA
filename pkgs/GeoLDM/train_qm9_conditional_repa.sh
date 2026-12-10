#!/usr/bin/env bash
set -euo pipefail

# QM9 conditional generation training with REPA.
# Usage:
#   bash train_qm9_conditional_repa.sh [alpha|gap|homo|lumo|mu|Cv|all]
#
# Environment overrides:
#   EXP_PREFIX=exp_cond           # exp name becomes ${EXP_PREFIX}_${property}_repa_cls when CLS_Z_DIM != 0
#   CUDA_VISIBLE_DEVICES=0        # choose GPU(s)
#   NUM_WORKERS=0
#   BATCH_SIZE=64
#   N_EPOCHS=3000
#   N_STABILITY_SAMPLES=500
#   ALIGNMENT_LAYER=-1
#   PROJECTOR_DIM=512
#   NODE_Z_DIM=1536
#   EDGE_Z_DIM=512
#   CLS_Z_DIM=1536                # set 0 to disable cls alignment
#   ALIGN_FACTOR=0.5
#   REPA_LAYER_WEIGHTING=uniform  # requires ALIGNMENT_LAYER=-1
#   REPA_ALIGN_TYPES="node cls"    # choose among: node edge cls
#   NO_WANDB=true                 # append --no_wandb

cd "$(dirname "${BASH_SOURCE[0]}")"

REQUESTED_PROPERTY="${1:-alpha}"
EXP_PREFIX="${EXP_PREFIX:-exp_cond}"
DATADIR="${DATADIR:-qm9/temp}"
NUM_WORKERS="${NUM_WORKERS:-0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
N_EPOCHS="${N_EPOCHS:-3000}"
N_STABILITY_SAMPLES="${N_STABILITY_SAMPLES:-500}"
ALIGNMENT_LAYER="${ALIGNMENT_LAYER:--1}"
PROJECTOR_DIM="${PROJECTOR_DIM:-512}"
NODE_Z_DIM="${NODE_Z_DIM:-1536}"
EDGE_Z_DIM="${EDGE_Z_DIM:-512}"
CLS_Z_DIM="${CLS_Z_DIM:-1536}"
ALIGN_FACTOR="${ALIGN_FACTOR:-0.5}"
REPA_ALIGN_TYPES="${REPA_ALIGN_TYPES:-node edge cls}"
REPA_LAYER_WEIGHTING="${REPA_LAYER_WEIGHTING:-learned}"
NO_WANDB="${NO_WANDB:-false}"
read -r -a REPA_ALIGN_TYPE_ARGS <<< "${REPA_ALIGN_TYPES}"

if [[ "${REQUESTED_PROPERTY}" == "all" ]]; then
    PROPERTIES=(alpha gap homo lumo mu Cv)
else
    PROPERTIES=("${REQUESTED_PROPERTY}")
fi

normalize_property() {
    local prop="$1"
    case "${prop}" in
        alpha|gap|homo|lumo|mu)
            CONDITIONING="${prop}"
            EXP_PROPERTY="${prop}"
            ;;
        Cv|cv)
            CONDITIONING="Cv"
            EXP_PROPERTY="cv"
            ;;
        *)
            echo "Unsupported property: ${prop}" >&2
            echo "Allowed values: alpha, gap, homo, lumo, mu, Cv, all" >&2
            exit 2
            ;;
    esac
}

run_one() {
    local prop="$1"
    normalize_property "${prop}"

    local repa_suffix="repa"
    if [[ "${CLS_Z_DIM}" != "0" ]]; then
        repa_suffix="repa_cls"
    fi
    local exp_name="${EXP_PREFIX}_${EXP_PROPERTY}_${repa_suffix}"
    local cmd=(
        python main_qm9.py
        --exp_name "${exp_name}"
        --model egnn_repa_dynamics
        --lr 1e-4
        --nf 192
        --n_layers 9
        --save_model True
        --diffusion_steps 1000
        --sin_embedding False
        --n_epochs "${N_EPOCHS}"
        --n_stability_samples "${N_STABILITY_SAMPLES}"
        --diffusion_noise_schedule polynomial_2
        --diffusion_noise_precision 1e-5
        --dequantization deterministic
        --include_charges False
        --diffusion_loss_type l2
        --batch_size "${BATCH_SIZE}"
        --normalize_factors "[1,8,1]"
        --conditioning "${CONDITIONING}"
        --datadir "${DATADIR}"
        --dataset qm9_repa_second_half
        --train_diffusion
        --trainable_ae
        --latent_nf 1
        --num_workers "${NUM_WORKERS}"
        --alignment_layer "${ALIGNMENT_LAYER}"
        --repa_layer_weighting "${REPA_LAYER_WEIGHTING}"
        --projector_dim "${PROJECTOR_DIM}"
        --node_z_dim "${NODE_Z_DIM}"
        --edge_z_dim "${EDGE_Z_DIM}"
        --cls_z_dim "${CLS_Z_DIM}"
        --align_factor "${ALIGN_FACTOR}"
        --repa_align_types "${REPA_ALIGN_TYPE_ARGS[@]}"
    )

    if [[ "${NO_WANDB}" == "true" ]]; then
        cmd+=(--no_wandb)
    fi

    echo "=================================================="
    echo "Training REPA conditional GeoLDM"
    echo "Property: ${CONDITIONING}"
    echo "Experiment: ${exp_name}"
    echo "=================================================="
    "${cmd[@]}"
}

for prop in "${PROPERTIES[@]}"; do
    run_one "${prop}"
done
