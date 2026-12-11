# Pipeline map for the submission

The Informa–GWAS comparison uses the original 40 shared transport settings and seven retained embeddings (280 conditions). Historical run directories store CODER as `umlsbert`, BCbert as `clinicalbert`, BCmodernbert as `clinicalmodernbert`, and modernbertST as `modernbertST1`. The other three identifiers are `bgem3dense`, `BCmodernbertST`, and `openai`. Historical eight-model summaries include `modernbertST2`. Use the seven-model summaries for submission values. [Model inventory](../fugw/paper_methods_report/model_inventory.csv) · [Submission summaries](../fugw/paper_methods_report/provenance/seven_model_revision)

The MeSH term–definition benchmark uses five overlap levels and 64 transport settings (320 alignments). The controlled simulation uses five completed embeddings, 540 mapping runs and 44 complete-case conditions for probability evaluation. [MeSH benchmark summaries and checks](../fugw/paper_methods_report/provenance/mesh)

| Manuscript analysis | Working directory and entry points | Required input / limitation |
| --- | --- | --- |
| MeSH source acquisition | `mesh/download_mesh.py`, `mesh/embed_mesh.py`, `mesh/mesh_dist_desc_plus_supp.py` | NLM XML; acquisition and ScopeNote selection inspected in historical sources |
| Main MeSH term–definition design | `fugw/mesh/`: `embed_mesh.py`, `generate_input.py` | 2026 preferred-term/own-concept ScopeNote table and embeddings; source preparation also uses the parent MeSH scripts |
| Main MeSH FUGW and candidates | `fugw/mesh/`: `fugw_cpu_v8.py`, `fugw_extract_1to1.py`, `fugw20261013.sh`, `fugw20261015.sh` | Designed 15,480-node sides at five overlap levels; dense transport requires substantial RAM |
| MeSH historical label fractions | `fugw/mesh/`: `compare_sample_fractions.py`, `../meddic/prevalence_calibrated_logistic.py` (the actual historical default) | Archived candidates and fixed split configuration; historical preprocessing differs from matched comparisons |
| MeSH matched feature ablation | `fugw/mesh/`: `compare_feature_combinations.py`, `run_feature_ablation.sh` | Archived experiment config and fixed evaluation rows; 5%, seeds 42–46, seven feature subsets |
| MeSH matched nonlinear learners | `fugw/mesh/`: `compare_nonlinear_models.py`, `run_nonlinear_models.sh --features pi C M` | Same outer rows and internal CV as matched ablation |
| MeSH extra embeddings and diagnostics | `fugw/mesh/`: `prepare_umlsbert_comparison.py`, `compare_additional_embeddings.py`, `analyze_shared_geometry.py`, `analyze_c_by_overlap.py`, `analyze_source_diagnostics.py` | Archived BGE/CODER features and candidate outputs; do not substitute main OpenAI results |
| Informa/GWAS primary processing | `fugw/paper_methods_report/provenance/primary_processing/reproduce_primary_tables.py` | `--data-dir` controlled parent data archive; `--output-dir` controlled destination; checks both Informa versions and ordered mapping inputs |
| Historical preprocessing evidence | `historical_notebooks/`, `historical_notebooks/embeddings/`, `embeddings/`, `gen_fugw_inputdata.py` | Code-only notebook copies; visible sequential notebook state is not an exact generation pipeline; no notebook outputs are published |
| Informa/GWAS alignment and candidate extraction | `fugw/informa_gwascatalog/`: `fugw_cpu_v7.py`, `fugw_extract_1to1.py`, dated FUGW launchers | Licensed 1,326-term Informa and 9,615-term GWAS dictionaries and historical embeddings; older grids differ |
| OpenAI reference judgement | `fugw/informa_gwascatalog/medical_relation_cli/`: `batch_openai_cli.py`, shared `common.py` | Private candidate terms; environment API key and paid requests; request logs remain restricted |
| Matched Informa fractions/features/learners | `fugw/informa_gwascatalog/`: `run_mesh_style_analysis.py`, `summarize_mesh_style_analysis.py`, `model_policy.py` | Labelled candidate CSVs and original configuration; manuscript retains seven distinct embeddings and 40 common settings |
| Informa threshold composition (main figure and table) | `fugw/informa_gwascatalog/plot_mesh_style_thresholds.py --submission` | Saved π+C+M logistic predictions and three-way judge labels. Pool held-out prediction counts across successful fits at 5% training. |
| Informa complete-case intervals | `fugw/informa_gwascatalog/`: `make_all_embedding_brier_ci_table.py` | Archived successful fits; 37 matched settings, five training seeds |
| Alternative reference judge | `fugw/informa_gwascatalog_claude/claude_judge_comparison/workflow.py`; `run_mapping_prediction.sh`, `compare_mapping_predictions.py` | Controlled exact ordered text-pair labels; original judge comparison retains 308 shared conditions after model exclusions |
| Top-ten and broad-reference analyses | `fugw/paper_methods_report/report_top10_comparison.py`, `top10_comparison/evaluate_alpha0.py`, `reanalyze_opus_successes.py`, `summarize_restricted27.py`, `validate_retry_success_reanalysis.py`, `alpha0_extension/validate_and_report.py` | Archived candidates, prior split membership and accepted retry labels; final supplement uses seven embeddings and 36 settings (252 conditions); do not submit retries again to reproduce tables |
| Corrected controlled simulation | `fugw/simulation/`: `prepare_mesh_catalog.py`, `build_conditions.py`, `embed_conditions.py`, `run_simulation.py`, `report_corrected_simulation.py`, `seed_confidence_intervals.py`, `report_model_trends.py`, `plot_corrected_intervals.py` | MeSH records, design/configs and checkpoint revisions; column-normalized features are additionally scaled to unit mean row energy; five completed models, 44 complete-case conditions and 20 seeds |
| Submission sources and PDFs | [Main manuscript](../fugw/paper_methods_report/main_vr1.tex), [supplement](../fugw/paper_methods_report/supp_vr1.tex), [build instructions](../fugw/paper_methods_report/README.md) | Build the supplement first so LaTeX resolves its labels in the main paper. |

## Reproduce the Informa threshold counts

From the repository root, supply the archived `mesh_style_analysis` directory containing the fit summary, configuration, coverage and saved predictions.

```bash
python fugw/informa_gwascatalog/plot_mesh_style_thresholds.py --submission \
  --input-dir /path/to/mesh_style_analysis --output-dir /path/to/report
```

The command writes `accepted_composition.csv` and plots for the unadjusted and prevalence-corrected probabilities. A candidate contributes once per fit in which it was evaluated. In the calibrated rows, the 1,397 successful fits contribute 370,185 held-out predictions at cutoff zero. At 0.50, 28,372 of 39,216 retained predictions were judged equivalent. At 0.90, the counts are 13,080 of 15,035. [Submission threshold counts](../fugw/paper_methods_report/provenance/seven_model_revision/threshold_composition.csv)

## Important boundaries

The primary reconstruction reproduces 37,220 Informa trait–gene pairs, all
407,079 GWAS rows and the ordered 1,326/9,615 mapping vocabularies. Informa
`status_num` is deliberately not regenerated: the two archived versions differ
in 11,806 values, and those scores are unused by concept mapping.

Historical Python scripts can contain absolute project/cache/environment paths.
`tools/check_release.py` lists affected files for local path configuration.
Saved experiment configurations, embedding model revisions and the historical
OpenAI embedding model identity are not recoverable merely from code. Do not
claim an exact end-to-end reproduction without those archived inputs.
