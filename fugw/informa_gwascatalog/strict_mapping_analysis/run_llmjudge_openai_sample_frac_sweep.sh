#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="${ROOT_DIR:-output}"
LOGISTIC_SCRIPT="${LOGISTIC_SCRIPT:-prevalence_calibrated_logistic.py}"
RUN_SCRIPT="${RUN_SCRIPT:-run_logistic_from_llmjudge_openai_sampled_labels_parallel_anyname.py}"
export SAMPLE_SWEEP_DIR="${SAMPLE_SWEEP_DIR:-llmjudge_openai_sample_frac_sweep}"
for frac in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do
  dest="${SAMPLE_SWEEP_DIR}/sample_frac_${frac}"
  mkdir -p "$dest"
  python3 "$RUN_SCRIPT" --root-dir "$ROOT_DIR" --logistic-script "$LOGISTIC_SCRIPT" \
    --output-dir "$dest" --sample-frac "$frac" --random-state "${RANDOM_STATE_BASE:-42}" \
    --covariate-cols "${COVARIATE_COLS:-pi_score,m_source,c_source}" --n-jobs "${N_JOBS:-4}" \
    --label-policies "${LABEL_POLICIES:-strict,broad,inclusive,conservative}" \
    > "$dest/run_logistic.log" 2> "$dest/run_logistic.err"
done
python3 - <<'PY'
import os
from pathlib import Path
import pandas as pd
root=Path(os.environ['SAMPLE_SWEEP_DIR'])
frames=[pd.read_csv(p) for p in sorted(root.glob('sample_frac_*/evaluation_summary.csv'))]
pd.concat(frames,ignore_index=True).to_csv(root/'evaluation_summary_all_sample_fracs.csv',index=False)
PY
