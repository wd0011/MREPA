#!/usr/bin/env bash
set -euo pipefail

ALIGNMENT_LAYER="${ALIGNMENT_LAYER:-9}"
EXP_NAME="${EXP_NAME:-edm_qm9_repa_layer${ALIGNMENT_LAYER}}"

export ALIGNMENT_LAYER
export EXP_NAME

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/train_edm_qm9_repa.sh"
