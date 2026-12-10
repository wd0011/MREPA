#!/usr/bin/env bash
set -euo pipefail

ALIGNMENT_LAYER="${ALIGNMENT_LAYER:-9}"
CONDITIONING="${CONDITIONING:-alpha}"
CONDITIONING_SLUG="${CONDITIONING// /_}"
EXP_NAME="${EXP_NAME:-edm_qm9_cond_${CONDITIONING_SLUG}_repa_layer${ALIGNMENT_LAYER}}"

export ALIGNMENT_LAYER
export CONDITIONING
export EXP_NAME

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/train_edm_qm9_cond_repa.sh"
