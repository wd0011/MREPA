#!/usr/bin/env bash
set -euo pipefail
# EDM MREPA: official EDM training hyperparameters plus node/edge/graph alignment.
# Defaults to torchrun with four processes, process-local teacher batches and prefetch.
EDM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${EDM_DIR}/train_e3_edm_geom_drugs_repa.sh" "$@"
