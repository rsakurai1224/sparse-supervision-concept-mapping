# Pipeline map for the latest manuscript and supplement

Run from the indicated working directory. All paths below are in this release.
Historical sources are preserved; this map distinguishes code availability from
recovery of an exact archived run. Large computation and paid API calls were not
rerun to assemble the release.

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
| Informa complete-case intervals | `fugw/informa_gwascatalog/`: `make_all_embedding_brier_ci_table.py` | Archived successful fits; 37 matched settings, five training seeds |
| ST2 prefix sensitivity | `fugw/informa_gwascatalog/`: `run_st2_prefix_experiment.py`, `summarize_st2_prefix_results.py`; `fugw/simulation/experiment_st2_prefix.py` | Prefix experiment has a separate protocol; do not pool with historical scores |
| Alternative reference judge | `fugw/informa_gwascatalog_claude/claude_judge_comparison/workflow.py`; `run_mapping_prediction.sh`, `compare_mapping_predictions.py` | Controlled exact ordered text-pair labels; original judge comparison retains 308 shared conditions after model exclusions |
| Top-ten and broad-reference analyses | `fugw/paper_methods_report/report_top10_comparison.py`, `top10_comparison/evaluate_alpha0.py`, `reanalyze_opus_successes.py`, `summarize_restricted27.py`, `validate_retry_success_reanalysis.py`, `alpha0_extension/validate_and_report.py` | Archived candidates, prior split membership and accepted retry labels; final supplement uses seven embeddings and 36 settings (252 conditions); do not submit retries again to reproduce tables |
| Corrected controlled simulation | `fugw/simulation/`: `prepare_mesh_catalog.py`, `build_conditions.py`, `embed_conditions.py`, `run_simulation.py`, `report_corrected_simulation.py`, `seed_confidence_intervals.py`, `report_model_trends.py`, `plot_corrected_intervals.py` | MeSH records, design/configs and checkpoint revisions; column-normalized features are additionally scaled to unit mean row energy; five completed models, 44 complete-case conditions and 20 seeds |
| Final presentation | `fugw/paper_methods_report/manuscripts.tex`, `supp.tex`, directly referenced `figures/` | Build supplement, then manuscript, then repeat to resolve cross-document refs; requires LaTeX packages in the TeX preamble |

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
