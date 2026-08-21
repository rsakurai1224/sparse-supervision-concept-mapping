# Uncertainty-aware biomedical concept alignment with FUGW

This repository contains analysis code for uncertainty-aware alignment of heterogeneous biomedical concepts using fused unbalanced Gromov–Wasserstein (FUGW) optimal transport, source-level transport-fitness diagnostics, and prevalence-calibrated logistic regression.

## Workflow

1. **FUGW alignment** — semantic feature matrices and within-resource geometry matrices are aligned with `fugw/gwascatalog_disgenet/fugw_cpu_v8.py`.
2. **Candidate extraction and fitness diagnosis** — one-to-one candidates are extracted from the FUGW coupling with linear-sum assignment; `M_source` and `C_source` quantify source-level marginal and structural mismatch.
3. **Prevalence-calibrated prediction** — `fugw/informa_gwascatalog/prediction_script.sh` evaluates FUGW-derived feature ablations and labelled sample fractions from 0.1 to 0.9.

Analyses include a controlled MEDDIC term–definition benchmark, GWAS Catalog→DisGeNET alignment, and Informa drug-development indication→GWAS Catalog alignment.

## Key files

```text
embeddings/                       embedding/similarity generation
fugw/meddic/                      controlled term–definition benchmark
fugw/gwascatalog_disgenet/        GWAS Catalog -> DisGeNET
fugw/informa_gwascatalog/         Informa -> GWAS Catalog and prediction

fugw/gwascatalog_disgenet/fugw_cpu_v8.py
fugw/gwascatalog_disgenet/fugw_extract_1to1.py
fugw/informa_gwascatalog/prevalence_calibrated_logistic.py
fugw/informa_gwascatalog/run_logistic_from_llmjudge_openai_sampled_labels_parallel_anyname.py
fugw/informa_gwascatalog/run_llmjudge_openai_sample_frac_sweep.sh
fugw/informa_gwascatalog/prediction_script.sh
```

## FUGW settings

The committed runners use:

```text
alpha   = {0.10, 0.50, 0.90}
rho     = {0.1, 1, 10, 50}
epsilon = {1e-5, 1e-4, 1e-3, 1e-2}
solver  = sinkhorn
dtype   = float32
```

Archived Informa–GWAS runs show 10 BCD steps and NVIDIA RTX 6000 Ada Generation GPUs.

### Source mass mismatch

For source node \(i\),

\[
u_i=\sum_k\pi_{ik},\qquad w_i=1/n,
\]

and the implementation computes

\[
M_i=\rho\left[u_i\log(u_i/w_i)-u_i+w_i\right].
\]

### Source structural contribution

With \(r_i=\sum_k\pi_{ik}\) and \(c_k=\sum_i\pi_{ik}\),

\[
C_i^{raw}=
\sum_jD_{X,ij}^2r_ir_j+
\sum_{k,l}D_{Y,kl}^2\pi_{ik}c_l-
2\sum_{j,k,l}D_{X,ij}D_{Y,kl}\pi_{ik}\pi_{jl}.
\]

The implementation rescales this vector so its sum equals the final GW loss.

## Candidate-pair construction

`fugw_extract_1to1.py` applies `scipy.optimize.linear_sum_assignment` to

\[
a_{ik}=-\log(\max(\pi_{ik},10^{-12})).
\]

The rectangular assignment returns `min(n_source, n_target)` mutually exclusive pairs. Unless `--topk` is specified, all assigned pairs are retained.

For the archived Informa–GWAS runs, the coupling is **1326 × 9615**, so **1,326 one-to-one candidate pairs** are produced before optional filtering.

## Ground truth

For Informa–GWAS prediction, the `relation` field in `*_llmjudge_openai.csv` is converted as:

```text
1  yes, possibly, possible, related
0  no
NA missing/unrecognized
```

These relation-derived labels are the operational evaluation truth in the current pipeline; they should not be described as an independently curated ontology gold standard.

## Prevalence-calibrated logistic regression

`prediction_script.sh` evaluates combinations of:

```text
pi_score
m_source
c_source
pi_score + c_source
pi_score + m_source
m_source + c_source
pi_score + m_source + c_source
```

Sample fractions are 0.1–0.9. Rows are sampled without replacement. With the default seed base 42, fraction-specific seeds are 43–51.

The model uses median imputation, standardization, `class_weight="balanced"`, and L2 logistic regression. If `C` is not supplied, `LogisticRegressionCV` chooses it from 10 candidates using up to 5-fold CV and negative log loss.

The target prevalence is the positive fraction in the sampled labelled subset. Calibration finds an intercept shift \(c\) such that

\[
\frac{1}{n_U}\sum_{i\in U}\sigma(\operatorname{logit}(p_i)+c)=\hat p.
\]

## Fitness-distribution metrics

`C_source` and `M_source` are separately transformed with shifted `log1p`. Global low–low thresholds are the pooled 25th percentiles.

The entropy analysis uses 30×30 bins with global limits at the pooled 0.1st and 99.9th percentiles:

\[
H=-\sum p_{ab}\log p_{ab},\qquad
H_{norm}=H/\log(30^2).
\]

The reported weighted score adds the probability-weighted distance of normalized bin midpoints from the low–low origin.

## Uncertainty bars

**The current code does not bootstrap the manuscript figures.** Plotting scripts report arithmetic **mean ± sample SD** across configurations (`ddof=1`). These should not be described as bootstrap confidence intervals unless the analysis is rerun with an explicit bootstrap procedure.

## Software and reproducibility

Required packages include:

```text
numpy
pandas
scipy
torch
fugw
scikit-learn
matplotlib
```

Exact versions are not pinned in the current repository and therefore should not be inferred. For the final manuscript release, record the actual environment:

```bash
python --version
python - <<'PY'
import fugw, torch, sklearn, pandas, numpy, scipy
for m in [fugw, torch, sklearn, pandas, numpy, scipy]:
    print(m.__name__, getattr(m, "__version__", "unknown"))
PY
uname -a
nvidia-smi
```

and commit an `environment.yml` or `requirements.txt`.

## Run

Example FUGW alignment:

```bash
python fugw_cpu_v8.py \
  -ff1 input/feat/GWAScatalog_openai_features.csv \
  -ff2 input/feat/DisGeNET_openai_features.csv \
  -fg1 input/dist/GWAScatalog_openai_dist.csv \
  -fg2 input/dist/DisGeNET_openai_dist.csv \
  -a 0.50 -r 1 -e 1e-03 \
  --device cuda:0 \
  --output_dir output
```

Run prevalence-calibration sweeps from `fugw/informa_gwascatalog/`:

```bash
bash prediction_script.sh
```

## Data availability

GWAS Catalog and DisGeNET are public resources subject to their respective terms. The Informa indication vocabulary derives from a non-public/commercial data source; access and redistribution must follow the applicable agreement.

## Code availability

For manuscript submission, tag the exact final commit and archive the release (for example with Zenodo) so the Code availability statement can cite an immutable DOI and commit SHA.

### Reproducibility note

Some historical runner scripts still refer to older filenames such as `fugw_cpu_v7.py`. The methodological reference implementation inspected for the manuscript is `fugw_cpu_v8.py`; harmonize runners before the final archival release.
