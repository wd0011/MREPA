#!/usr/bin/env bash
set -euo pipefail

# QM9 conditional generation training without REPA.
# Usage:
#   bash train_qm9_conditional_plain.sh [alpha|gap|homo|lumo|mu|Cv|all]
#
# Environment overrides:
#   EXP_PREFIX=exp_cond           # exp name becomes ${EXP_PREFIX}_${property}_plain
#   CUDA_VISIBLE_DEVICES=0        # choose GPU(s)
#   NUM_WORKERS=0
#   BATCH_SIZE=64
#   N_EPOCHS=3000
#   N_STABILITY_SAMPLES=500
#   NO_WANDB=true                 # append --no_wandb

cd "$(dirname "${BASH_SOURCE[0]}")"

REQUESTED_PROPERTY="${1:-alpha}"
EXP_PREFIX="${EXP_PREFIX:-exp_cond}"
NUM_WORKERS="${NUM_WORKERS:-0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
N_EPOCHS="${N_EPOCHS:-3000}"
N_STABILITY_SAMPLES="${N_STABILITY_SAMPLES:-500}"
NO_WANDB="${NO_WANDB:-false}"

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

    local exp_name="${EXP_PREFIX}_${EXP_PROPERTY}_plain"
    local cmd=(
        python main_qm9.py
        --exp_name "${exp_name}"
        --model egnn_dynamics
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
        --dataset qm9_second_half
        --train_diffusion
        --trainable_ae
        --latent_nf 1
        --num_workers "${NUM_WORKERS}"
    )

    if [[ "${NO_WANDB}" == "true" ]]; then
        cmd+=(--no_wandb)
    fi

    echo "=================================================="
    echo "Training plain conditional GeoLDM"
    echo "Property: ${CONDITIONING}"
    echo "Experiment: ${exp_name}"
    echo "=================================================="
    "${cmd[@]}"
}

for prop in "${PROPERTIES[@]}"; do
    run_one "${prop}"
done
