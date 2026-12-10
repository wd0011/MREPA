#!/usr/bin/env bash
# Install the Linux CUDA 12.1 environment used for release validation.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "Usage: bash install.sh [ENV_PREFIX]"
  echo "Default: create the conda environment named mrepa."
  echo "ENV_PREFIX: create the environment at this path instead."
  exit 0
fi
if (( $# > 1 )); then
  echo "Usage: bash install.sh [ENV_PREFIX]" >&2
  exit 2
fi

if (( $# == 1 )); then
  ENV_ARGS=(-p "$1")
else
  ENV_ARGS=(-n mrepa)
fi

conda create -y "${ENV_ARGS[@]}" python=3.9.23 pip
conda install -y "${ENV_ARGS[@]}" -c conda-forge openbabel

pip_install() {
  conda run --no-capture-output "${ENV_ARGS[@]}" python -m pip install "$@"
}

pip_install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip_install torch-geometric==2.6.1
pip_install pyg_lib==0.4.0+pt23cu121 torch_scatter==2.1.2+pt23cu121 \
  torch_sparse==0.6.18+pt23cu121 torch_cluster==1.6.3+pt23cu121 \
  torch_spline_conv==1.2.2+pt23cu121 --only-binary=:all: \
  -f https://data.pyg.org/whl/torch-2.3.0+cu121.html
pip_install -r "$ROOT/requirements.txt"
pip_install -e "$ROOT/pkgs/unimol_tools" --no-deps
conda run --no-capture-output "${ENV_ARGS[@]}" python -m pip check

if (( $# == 1 )); then
  printf 'Installation complete. Activate with: conda activate %q\n' "$1"
else
  echo "Installation complete. Activate with: conda activate mrepa"
fi
