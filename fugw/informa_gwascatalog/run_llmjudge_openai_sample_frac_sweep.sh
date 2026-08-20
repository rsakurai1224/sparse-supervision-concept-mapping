#!/usr/bin/env bash
set -euo pipefail

# Run run_logistic_from_llmjudge_openai_sampled_labels_parallel_anyname.py
# for sample-frac = 0.1, 0.2, ..., 0.9, then summarize each result set.
#
# This script assumes:
#   - *_llmjudge_openai.csv files are under ROOT_DIR
#   - run_logistic_from_llmjudge_openai_sampled_labels_parallel_anyname.py is available
#   - summarize_llmjudge_openai_predictions.py is available
#   - prevalence_calibrated_logistic.py is available
#
# Important:
#   run_logistic_from_llmjudge_openai_sampled_labels_parallel_anyname.py writes
#   *_llmjudge_openai_addlabels.csv and *_llmjudge_openai_prediction.csv next to
#   the input *_llmjudge_openai.csv files. To avoid overwriting results across
#   sample fractions, this script moves those generated files into:
#
#       SAMPLE_SWEEP_DIR/sample_frac_0.1/
#       SAMPLE_SWEEP_DIR/sample_frac_0.2/
#       ...
#
# and then summarizes each sample-specific directory.

ROOT_DIR="${ROOT_DIR:-output}"
LOGISTIC_SCRIPT="${LOGISTIC_SCRIPT:-prevalence_calibrated_logistic.py}"
RUN_SCRIPT="${RUN_SCRIPT:-run_logistic_from_llmjudge_openai_sampled_labels_parallel_anyname.py}"
SUMMARY_SCRIPT="${SUMMARY_SCRIPT:-summarize_llmjudge_openai_predictions_with_relation_truth_v2.py}"

SAMPLE_SWEEP_DIR="${SAMPLE_SWEEP_DIR:-llmjudge_openai_sample_frac_sweep}"
COVARIATE_COLS="${COVARIATE_COLS:-pi_score,m_source,c_source}"
N_JOBS="${N_JOBS:-4}"
RANDOM_STATE_BASE="${RANDOM_STATE_BASE:-42}"

# Fractions to test.
SAMPLE_FRACS=("0.1" "0.2" "0.3" "0.4" "0.5" "0.6" "0.7" "0.8" "0.9")

mkdir -p "${SAMPLE_SWEEP_DIR}"

echo "ROOT_DIR=${ROOT_DIR}"
echo "LOGISTIC_SCRIPT=${LOGISTIC_SCRIPT}"
echo "RUN_SCRIPT=${RUN_SCRIPT}"
echo "SUMMARY_SCRIPT=${SUMMARY_SCRIPT}"
echo "SAMPLE_SWEEP_DIR=${SAMPLE_SWEEP_DIR}"
echo "COVARIATE_COLS=${COVARIATE_COLS}"
echo "N_JOBS=${N_JOBS}"
echo "RANDOM_STATE_BASE=${RANDOM_STATE_BASE}"
echo

if [[ ! -d "${ROOT_DIR}" ]]; then
  echo "ERROR: ROOT_DIR does not exist: ${ROOT_DIR}" >&2
  exit 1
fi

if [[ ! -f "${LOGISTIC_SCRIPT}" ]]; then
  echo "ERROR: LOGISTIC_SCRIPT does not exist: ${LOGISTIC_SCRIPT}" >&2
  exit 1
fi

if [[ ! -f "${RUN_SCRIPT}" ]]; then
  echo "ERROR: RUN_SCRIPT does not exist: ${RUN_SCRIPT}" >&2
  exit 1
fi

if [[ ! -f "${SUMMARY_SCRIPT}" ]]; then
  echo "ERROR: SUMMARY_SCRIPT does not exist: ${SUMMARY_SCRIPT}" >&2
  exit 1
fi

cleanup_current_outputs() {
  echo "[cleanup] Removing current generated addlabels/prediction files under ${ROOT_DIR}"
  find "${ROOT_DIR}" -type f \( \
    -name "*_llmjudge_openai_addlabels.csv" -o \
    -name "*_llmjudge_openai_prediction.csv" -o \
    -name "*_llmjudge_openai_predictions.csv" \
  \) -delete
}

copy_or_move_outputs_for_fraction() {
  local frac="$1"
  local frac_dir="$2"

  mkdir -p "${frac_dir}"

  echo "[collect] Copying generated files into ${frac_dir}"

  # Copy generated prediction/addlabels files while preserving relative paths.
  # Use cp rather than mv so that later inspection in the original directory is
  # still possible until cleanup_current_outputs is called at the next loop.
  while IFS= read -r -d '' f; do
    rel="${f#${ROOT_DIR}/}"
    dest="${frac_dir}/${rel}"
    mkdir -p "$(dirname "${dest}")"
    cp -f "${f}" "${dest}"
  done < <(find "${ROOT_DIR}" -type f \( \
    -name "*_llmjudge_openai_addlabels.csv" -o \
    -name "*_llmjudge_openai_prediction.csv" -o \
    -name "*_llmjudge_openai_predictions.csv" \
  \) -print0)

  # Also copy the truth/source *_llmjudge_openai.csv files so that summary
  # scripts that need the corresponding judge CSV can run inside frac_dir.
  while IFS= read -r -d '' f; do
    rel="${f#${ROOT_DIR}/}"
    dest="${frac_dir}/${rel}"
    mkdir -p "$(dirname "${dest}")"
    cp -f "${f}" "${dest}"
  done < <(find "${ROOT_DIR}" -type f -name "*_llmjudge_openai.csv" \
    ! -name "*_llmjudge_openai_addlabels.csv" \
    ! -name "*_llmjudge_openai_prediction.csv" \
    ! -name "*_llmjudge_openai_predictions.csv" \
    -print0)

  echo "${frac}" > "${frac_dir}/sample_frac.txt"
}

run_one_fraction() {
  local frac="$1"
  local frac_label
  frac_label="$(printf "%s" "${frac}" | tr "." "p")"
  local frac_dir="${SAMPLE_SWEEP_DIR}/sample_frac_${frac}"

  # Use a deterministic but different seed per fraction.
  # 0.1 -> +1, 0.2 -> +2, ...
  local frac_int
  frac_int="$(python3 - <<PY
frac = float("${frac}")
print(int(round(frac * 10)))
PY
)"
  local random_state=$((RANDOM_STATE_BASE + frac_int))

  echo
  echo "============================================================"
  echo "[sample-frac=${frac}] Start"
  echo "frac_dir=${frac_dir}"
  echo "random_state=${random_state}"
  echo "============================================================"

  rm -rf "${frac_dir}"
  mkdir -p "${frac_dir}"

  cleanup_current_outputs

  python3 "${RUN_SCRIPT}" \
    --root-dir "${ROOT_DIR}" \
    --logistic-script "${LOGISTIC_SCRIPT}" \
    --sample-frac "${frac}" \
    --random-state "${random_state}" \
    --covariate-cols "${COVARIATE_COLS}" \
    --n-jobs "${N_JOBS}" \
    --overwrite \
    > "${frac_dir}/run_logistic.log" \
    2> "${frac_dir}/run_logistic.err"

  copy_or_move_outputs_for_fraction "${frac}" "${frac_dir}"

  echo "[summary] Running ${SUMMARY_SCRIPT} for ${frac_dir}"

  python3 "${SUMMARY_SCRIPT}" \
    --root-dir "${frac_dir}" \
    --summary-csv "${frac_dir}/llmjudge_openai_prediction_summary.csv" \
    --combined-csv "${frac_dir}/llmjudge_openai_prediction_combined.csv" \
    > "${frac_dir}/summarize.log" \
    2> "${frac_dir}/summarize.err"

  echo "[sample-frac=${frac}] Done"
}

for frac in "${SAMPLE_FRACS[@]}"; do
  run_one_fraction "${frac}"
done

echo
echo "============================================================"
echo "[final] Combining per-fraction summaries"
echo "============================================================"

python3 - <<'PY'
from pathlib import Path
import pandas as pd
import os

#sweep_dir = Path("llmjudge_openai_sample_frac_sweep")
sweep_dir = Path(
    os.environ.get(
        "SAMPLE_SWEEP_DIR",
        "llmjudge_openai_sample_frac_sweep"
    )
)
frames = []

for summary_path in sorted(sweep_dir.glob("sample_frac_*/llmjudge_openai_prediction_summary.csv")):
    frac_dir = summary_path.parent
    frac_txt = frac_dir / "sample_frac.txt"
    if frac_txt.exists():
        sample_frac = float(frac_txt.read_text().strip())
    else:
        # Fallback: sample_frac_0.1
        sample_frac = float(frac_dir.name.replace("sample_frac_", ""))

    df = pd.read_csv(summary_path)
    df.insert(0, "sample_frac", sample_frac)
    frames.append(df)

if not frames:
    raise SystemExit("No per-fraction summary files found.")

out = pd.concat(frames, ignore_index=True)
sort_cols = [c for c in ["sample_frac", "epsilon", "rho", "alpha", "relative_path"] if c in out.columns]
if sort_cols:
    out = out.sort_values(sort_cols, na_position="last")

out_path = sweep_dir / "llmjudge_openai_prediction_summary_all_sample_fracs.csv"
out.to_csv(out_path, index=False)
print(f"Saved: {out_path}")
print(f"Rows: {len(out)}")
PY

echo
echo "All done."
echo "Combined summary:"
echo "  ${SAMPLE_SWEEP_DIR}/llmjudge_openai_prediction_summary_all_sample_fracs.csv"
