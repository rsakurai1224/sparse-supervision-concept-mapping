#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Existing predictions: bash run_strict_mapping_analysis.sh
# Refit strict only, then plot: REFIT=1 ROOT_DIR=output bash run_strict_mapping_analysis.sh
SAMPLE_SWEEP_DIR="${SAMPLE_SWEEP_DIR:-llmjudge_openai_sample_frac_sweep}"
if [[ "${REFIT:-0}" == 1 ]]; then
  LABEL_POLICIES=strict SAMPLE_SWEEP_DIR="$SAMPLE_SWEEP_DIR" \
    RUN_SCRIPT="${RUN_SCRIPT:-${SCRIPT_DIR}/run_logistic_from_llmjudge_openai_sampled_labels_parallel_anyname.py}" \
    bash "${SCRIPT_DIR}/run_llmjudge_openai_sample_frac_sweep.sh"
fi
python3 "${SCRIPT_DIR}/plot_strict_mapping_evaluation.py" \
  --root-dir "$SAMPLE_SWEEP_DIR" --output-dir "${FIGURE_DIR:-strict_mapping_figures}"
