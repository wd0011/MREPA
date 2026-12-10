#!/usr/bin/env bash
set -euo pipefail
# EDM Base, using the official GEOM-Drugs training hyperparameters.
# Defaults to torchrun with four processes and a total batch of 64.
EDM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${EDM_DIR}/train_e3_edm_geom_drugs_base.sh" "$@"
