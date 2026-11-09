#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$script_dir/../simulation/vendor${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/informa-prefix-mpl}"
python_bin="${PYTHON_BIN:-python}"
"$python_bin" "$script_dir/run_st2_prefix_experiment.py" "$@"
case "${1:-all}" in
  all|evaluate|report) report_args=()
    args=("$@")
    for ((i=1;i<${#args[@]};i++)); do
      if [[ "${args[i]}" == --output-dir ]]; then report_args+=(--output-dir "${args[i+1]}"); fi
    done
    "$python_bin" "$script_dir/summarize_st2_prefix_results.py" "${report_args[@]}" ;;
esac
