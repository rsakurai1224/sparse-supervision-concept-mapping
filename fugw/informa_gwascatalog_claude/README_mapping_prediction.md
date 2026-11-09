# Mapping prediction using Claude labels

Run `bash informa_gwascatalog_claude/run_mapping_prediction.sh` from the repository root. The same command resumes verified checkpoints.

Uses the shared current OpenAI logistic regression implementation, with Claude expanded candidate files as input. Raw labels and OpenAI results are preserved. Only logistic regression is fitted; nonlinear models are outside this run.

- Reference labels: yes=1, related/no=0; unresolved labels excluded before splitting, with original row IDs preserved.
- Eight embedding identifiers; duplicate modernbert excluded in favor of clinicalmodernbert.
- Fixed 20% evaluation split (seed 2026); training fractions 5%, 10%, 20%, 40%, seeds 42–46.
- Prevalence estimated from the training labels only; intercept correction makes mean evaluation probability match training prevalence without using evaluation labels.
- Same balanced logistic regression, fold-local preprocessing, up to five stratified CV folds, ten regularization candidates and log-loss selection as OpenAI.
- Fractions analysis uses pi+C+M; seven feature combinations are fitted at 5% training fraction.
- Minority class counts below two produce explicit skipped fits.

The current expanded Claude `output` includes 454 conditions, covering all 353 conditions in the saved OpenAI mesh_style_analysis config plus 101 additional conditions. Historical output20260420 and ST2 prefix experiments are excluded. Overall summaries therefore have different coverage from the saved OpenAI results; compare matched conditions for judge comparisons.

Outputs in `mesh_style_analysis/`: config.json (input hashes/settings), input_audit.csv, evaluation_summary.csv, coverage.json, completion.json, and per-model predictions/checkpoints in runs/. Grouped summaries and plots are in sample_frac_experiments/ and feature_ablation/. Predictions contain evaluation rows only, matching the current OpenAI workflow. `loss_diagnostics*` reuse the existing OpenAI-side FUGW diagnostics because these scores precede the LLM judge.

These predictions and evaluations use LLM references, rather than independently adjudicated ground truth.

Validation: `python informa_gwascatalog_claude/validate_mapping_prediction.py` checks completed status, train/evaluation separation, saved reference labels, probability ranges, and corrected means against training prevalence. Results are saved in mesh_style_analysis/validation.json. openai_input_parity.json records the exact candidate/feature parity check across the 353 shared input conditions.
