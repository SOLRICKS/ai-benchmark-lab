#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ ! -x .venv/bin/python ]]; then bash setup_linux.sh; fi
if [[ ! ${1:-} =~ ^cu[0-9]+$ ]]; then echo 'Usage: bash install_cuda_linux.sh cu130 (choose supported CUDA wheel index)' >&2; exit 2; fi
.venv/bin/python -m pip install --upgrade torch --index-url "https://download.pytorch.org/whl/$1"
.venv/bin/python -m benchmark_lab check
