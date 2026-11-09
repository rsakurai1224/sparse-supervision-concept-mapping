#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/informa-mpl}"
exec "${PYTHON_BIN:-python}" \
  "$script_dir/../informa_gwascatalog/run_mesh_style_analysis.py" \
  --input-root "$script_dir/claude_judge_comparison/expanded/output" \
  --judge claude --output-dir "$script_dir/mesh_style_analysis" \
  --stages fractions ablation --models logistic --n-jobs 16 "$@"
