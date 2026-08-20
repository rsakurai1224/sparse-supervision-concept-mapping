output_dir="llmjudge_output"

export OPENAI_API_KEY="<api key>"

# use openai api
python3 medical_relation_cli/batch_openai_cli.py submit \
  --root ./output/ \
  --workdir $output_dir \
  --model gpt-5.2

time_stamp="<time stamp>" 
python3 medical_relation_cli/batch_openai_cli.py poll_and_merge \
  --history-csv "$output_dir/openai_batch_job_history_${time_stamp}.csv"


