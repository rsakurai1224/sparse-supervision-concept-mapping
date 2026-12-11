# Sparse supervision supports assessment of biomedical concept mappings

This repository accompanies the submission on scoring biomedical concept mappings with sparse labels. The main analysis covers seven embeddings across 40 shared Informa–GWAS Catalog settings and 320 MeSH term–definition alignments.

- Read the [main paper (PDF)](fugw/paper_methods_report/main_vr1.pdf) and [supplement (PDF)](fugw/paper_methods_report/supp_vr1.pdf).
- Build the LaTeX sources with the [paper build instructions](fugw/paper_methods_report/README.md).
- Find the analysis scripts in the [pipeline map](docs/PIPELINES.md), the checkpoint identifiers in the [model inventory](fugw/paper_methods_report/model_inventory.csv), and numerical summaries and checks in [provenance](fugw/paper_methods_report/provenance).

The pipeline directories preserve historical runs and their original model identifiers. The pipeline map identifies the cohorts used for submission. Reproducing the fits requires archived inputs and run configurations. The [data access guide](docs/DATA_ACCESS.md) describes the licensed inputs and the records held outside this repository.

## Environment

Use Python 3.10 or newer in a fresh environment:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python tools/check_release.py
```

`requirements.txt` covers tabular analysis. Install `requirements-embeddings.txt`
only for embedding generation and GPU transport. Dependency ranges are setup
guidance, not a recovered lockfile of every historical experiment. Preserve the
archived per-run configuration, model revisions and package-version metadata.
API keys belong in environment variables, never source files or notebooks.

Start with `--help` on the Python entry points listed in the pipeline map. Some
historical scripts execute immediately on import and expect archived files;
do not import every script as a discovery mechanism. Shell wrappers use
`PYTHON_BIN` or `python`; legacy Python paths are inventoried by the release check.

## Data layout

For a licensed local run, install this repository as `PROJECT/repo` and retain
licensed data outside the repository, for example `PROJECT/data` and
`PROJECT/restricted_runs`. Scripts with historical relative defaults may require
an ignored runtime directory inside their pipeline folder or explicit CLI path
arguments. Keep runtime files ignored and never use `git add -f` for them.

The repository has no assigned source-code licence. Data-provider terms apply separately.
