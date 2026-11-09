#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-output}"
SAMPLE_SWEEP_DIR="${SAMPLE_SWEEP_DIR:-llmjudge_openai_yes_only_evaluation}"
METADATA_CSV="${METADATA_CSV:?Set METADATA_CSV to the input/model/FUGW manifest}"
RUN_SCRIPT="${RUN_SCRIPT:-${SCRIPT_DIR}/run_logistic_from_llmjudge_openai_sampled_labels_parallel_anyname.py}"
LOGISTIC_SCRIPT="${LOGISTIC_SCRIPT:-${SCRIPT_DIR}/prevalence_calibrated_logistic.py}"
SAMPLE_FRACS="${SAMPLE_FRACS:-0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9}"
mkdir -p "${SAMPLE_SWEEP_DIR}"
for frac in ${SAMPLE_FRACS}; do
  frac_dir="${SAMPLE_SWEEP_DIR}/sample_frac_${frac}"
  mkdir -p "${frac_dir}"
  cluster_args=()
  if [[ -n "${CLUSTER_COL:-}" ]]; then cluster_args=(--cluster-col "${CLUSTER_COL}"); fi
  python3 "${RUN_SCRIPT}" --root-dir "${ROOT_DIR}" \
    --logistic-script "${LOGISTIC_SCRIPT}" --output-dir "${frac_dir}" \
    --metadata-csv "${METADATA_CSV}" --sample-frac "${frac}" \
    --random-state "${RANDOM_STATE_BASE:-42}" --n-jobs "${N_JOBS:-4}" \
    --covariate-cols "${COVARIATE_COLS:-pi_score,m_source,c_source}" \
    --bootstrap "${BOOTSTRAP:-500}" --confidence "${CONFIDENCE:-0.95}" \
    --bins "${BINS:-10}" --thresholds "${THRESHOLDS:-0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99,1}" \
    "${cluster_args[@]}" --overwrite > "${frac_dir}/run.log" 2> "${frac_dir}/run.err"
done
python3 - "${SAMPLE_SWEEP_DIR}" <<'PY'
import sys
from pathlib import Path
import pandas as pd
root=Path(sys.argv[1])
for name in ['per_run_metrics.csv','group_metrics.csv']:
    paths=sorted(root.glob('sample_frac_*/'+name))
    if not paths: raise SystemExit('No results found')
    pd.concat([pd.read_csv(p) for p in paths],ignore_index=True).to_csv(root/('all_sample_fracs_'+name),index=False)
PY
python3 "${SCRIPT_DIR}/plot_probability_evaluation.py" \
  --metrics-csv "${SAMPLE_SWEEP_DIR}/all_sample_fracs_group_metrics.csv" \
  --output-dir "${SAMPLE_SWEEP_DIR}/comparison_figures" \
  --threshold "${PLOT_THRESHOLD:-0.5}"
