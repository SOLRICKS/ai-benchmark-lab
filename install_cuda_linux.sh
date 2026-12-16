#!/usr/bin/env bash
# Install CUDA PyTorch on Linux.

set -euo pipefail
cd -- "$(dirname -- "$0")"

CUDA_BUILD="${1:-}"

if [[ -z "$CUDA_BUILD" ]]; then
    echo "Select a compatible PyTorch CUDA build:"
    echo "https://pytorch.org/get-started/locally/"
    read -r -p "CUDA build: " CUDA_BUILD
fi

if [[ ! "$CUDA_BUILD" =~ ^cu[0-9]+$ ]]; then
    echo "Invalid CUDA build." >&2
    exit 2
fi

if [[ ! -x .venv/bin/python ]]; then
    bash setup_linux.sh
fi

.venv/bin/python -m pip install --upgrade torch --index-url "https://download.pytorch.org/whl/$CUDA_BUILD"
.venv/bin/python -m benchmark_lab check