#!/usr/bin/env bash
# Follow existing model loaders/API settings, resume each model independently.
set -uo pipefail
simulation_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python}"
export PYTHONPATH="$simulation_dir/vendor${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$simulation_dir/logs"
failed=0
mapfile -t models < <("$python_bin" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))))' "$simulation_dir/config/models.json")
for model in "${models[@]}"; do
  echo "Embedding: $model"
  if ! bash "$simulation_dir/run_pipeline.sh" embed --models "$model" --batch-size 16 "$@" > "$simulation_dir/logs/embed_resume_${model}.log" 2>&1; then
    echo "Unavailable: $model (see logs/embed_resume_${model}.log)"
    failed=1
    continue
  fi
  echo "Evaluating: $model"
  if ! bash "$simulation_dir/run_pipeline.sh" evaluate --models "$model" \
      --output-dir "$simulation_dir/results_by_model_unit_energy/$model" \
      --tol-uot 1e-6 --tol-bcd 1e-8 --tol-loss 1e-8 > "$simulation_dir/logs/evaluate_resume_${model}.log" 2>&1; then
    echo "Evaluation failed: $model"
    failed=1
  fi
done
"$python_bin" "$simulation_dir/collect_completed_models.py" --results-root "$simulation_dir/results_by_model_unit_energy" --output-dir "$simulation_dir/results_available_unit_energy"
exit "$failed"
