#!/usr/bin/env bash
set -euo pipefail
simulation_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONPATH="$simulation_dir/vendor${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/fugw-simulation-mpl}"
python_bin="${PYTHON_BIN:-python}"
stage="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$stage" in
  catalog) exec "$python_bin" "$simulation_dir/prepare_mesh_catalog.py" "$@" ;;
  prepare) exec "$python_bin" "$simulation_dir/build_conditions.py" "$@" ;;
  embed) exec "$python_bin" "$simulation_dir/embed_conditions.py" "$@" ;;
  evaluate) exec "$python_bin" "$simulation_dir/run_simulation.py" "$@" ;;
  report) exec "$python_bin" "$simulation_dir/summarize_results.py" "$@" ;;
  test) exec "$python_bin" -m unittest discover -s "$simulation_dir" -p 'test_*.py' -v "$@" ;;
  *) echo 'Usage: bash simulation/run_pipeline.sh {catalog|prepare|embed|evaluate|report|test} [stage arguments]'; [[ "$stage" == help ]] ;;
esac
