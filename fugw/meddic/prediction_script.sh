python add_labels_and_run_logistic_all_patterns_parallel.py \
  --root-dir output \
  --logistic-script prevalence_calibrated_logistic.py \
  --n-jobs 8 \
  --overwrite

python evaluate_prediction_all_patterns.py \
  --root-dir output \
  --summary-file evaluation_summary.csv


python summarize_evaluation_by_pattern.py \
  --input evaluation_summary.csv \
  --output-dir evaluation_summary_plots