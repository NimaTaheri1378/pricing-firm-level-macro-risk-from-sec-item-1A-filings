#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${SEC_RISK_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_ROOT"
export SEC_RISK_PROJECT_ROOT="$PWD"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CONDA_PKGS_DIRS="$PWD/.cache/conda_pkgs"
export PIP_CACHE_DIR="$PWD/.cache/pip"
export HF_HOME="$PWD/.cache/huggingface"
export TRANSFORMERS_CACHE="$PWD/.cache/huggingface"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
mkdir -p logs/runs .cache
PYTHON_BIN="${SEC_RISK_PYTHON:-$HOME/.conda/envs/ml_core/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python)"
fi
"$PYTHON_BIN" -m sec_risk_pricing.cli full --run-id "${1:-full_$(date +%Y%m%d_%H%M%S)}"
