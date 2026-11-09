#python3 run_logistic_from_llmjudge_openai_sampled_labels_parallel_anyname.py \
#  --root-dir output \
#  --logistic-script prevalence_calibrated_logistic.py \
#  --sample-frac 0.1 \
#  --random-state 42 \
#  --covariate-cols pi_score,m_source,c_source \
#  --n-jobs 4 \
#  --overwrite
#
#python3 summarize_llmjudge_openai_predictions_with_relation_truth_v2.py \
#  --root-dir output \
#  --summary-csv output/llmjudge_openai_prediction_summary_with_relation_truth_v2.csv


bash run_llmjudge_openai_sample_frac_sweep.sh # pi_score,m_score,c_score

SAMPLE_SWEEP_DIR="llmjudge_openai_sample_frac_sweep_pattern1" COVARIATE_COLS="pi_score" bash ./run_llmjudge_openai_sample_frac_sweep.sh 
SAMPLE_SWEEP_DIR="llmjudge_openai_sample_frac_sweep_pattern2" COVARIATE_COLS="m_source" bash ./run_llmjudge_openai_sample_frac_sweep.sh
SAMPLE_SWEEP_DIR="llmjudge_openai_sample_frac_sweep_pattern3" COVARIATE_COLS="c_source" bash ./run_llmjudge_openai_sample_frac_sweep.sh
SAMPLE_SWEEP_DIR="llmjudge_openai_sample_frac_sweep_pattern4" COVARIATE_COLS="pi_score,c_source" bash ./run_llmjudge_openai_sample_frac_sweep.sh
SAMPLE_SWEEP_DIR="llmjudge_openai_sample_frac_sweep_pattern5" COVARIATE_COLS="pi_score,m_source" bash ./run_llmjudge_openai_sample_frac_sweep.sh
SAMPLE_SWEEP_DIR="llmjudge_openai_sample_frac_sweep_pattern6" COVARIATE_COLS="m_source,c_source" bash ./run_llmjudge_openai_sample_frac_sweep.sh

#python3 plot_llmjudge_openai_sample_frac_summary.py
python3 plot_llmjudge_openai_sample_frac_summary_by_model.py --input-csv "llmjudge_openai_sample_frac_sweep_pattern1/llmjudge_openai_prediction_summary_all_sample_fracs.csv"

python3 plot_llmjudge_openai_sample_frac_summary_by_model.py --input-csv "llmjudge_openai_sample_frac_sweep_pattern2/llmjudge_openai_prediction_summary_all_sample_fracs.csv"

python3 plot_llmjudge_openai_sample_frac_summary_by_model.py --input-csv "llmjudge_openai_sample_frac_sweep_pattern3/llmjudge_openai_prediction_summary_all_sample_fracs.csv"

python3 plot_llmjudge_openai_sample_frac_summary_by_model.py --input-csv "llmjudge_openai_sample_frac_sweep_pattern4/llmjudge_openai_prediction_summary_all_sample_fracs.csv"

python3 plot_llmjudge_openai_sample_frac_summary_by_model.py --input-csv "llmjudge_openai_sample_frac_sweep_pattern5/llmjudge_openai_prediction_summary_all_sample_fracs.csv"

python3 plot_llmjudge_openai_sample_frac_summary_by_model.py --input-csv "llmjudge_openai_sample_frac_sweep_pattern6/llmjudge_openai_prediction_summary_all_sample_fracs.csv"




