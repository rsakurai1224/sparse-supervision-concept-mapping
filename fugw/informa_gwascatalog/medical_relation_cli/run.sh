output_dir="llmjudge_output"

#export ANTHROPIC_API_KEY="REDACTED_USE_ENVIRONMENT_VARIABLE"
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY in the environment}"

# use openai api
python3 medical_relation_cli/batch_openai_cli.py submit \
  --root ./output/ \
  --workdir $output_dir \
  --model gpt-5.2

#time_stamp="20260709_151329"
#time_stamp="20260715_134303"
#time_stamp="20260810_145552" #  for modernbert, clinicalbert, clinicalmodernbert
#time_stamp="20260814_110734" # for BCmodernbertST
time_stamp="20260814_170802" # for modernbertST1, modernbertST2
python3 medical_relation_cli/batch_openai_cli.py poll_and_merge \
  --history-csv "$output_dir/openai_batch_job_history_${time_stamp}.csv"




# use claude api
python3 medical_relation_cli/batch_anthropic_cli.py submit \
  --root ./output/ \
  --workdir "$output_dir" \
  --model claude-opus-4-5

time_stamp="X"
python3 medical_relation_cli/batch_anthropic_cli.py poll_and_merge \
  --history-csv "$output_dir/anthropic_batch_job_history_${time_stamp}.csv"
