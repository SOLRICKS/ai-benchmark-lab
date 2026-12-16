#!/usr/bin/env bash
# Launch the benchmark on Linux.

set -euo pipefail
cd -- "$(dirname -- "$0")"
.venv/bin/python -m benchmark_lab run "$@"
