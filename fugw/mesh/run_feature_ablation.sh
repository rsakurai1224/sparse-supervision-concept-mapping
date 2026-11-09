#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mesh-mpl}"
export OPENBLAS_NUM_THREADS="${ABLATION_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${ABLATION_BLAS_THREADS:-1}"
exec "${PYTHON_BIN:-python}" "$script_dir/compare_feature_combinations.py" "$@"
