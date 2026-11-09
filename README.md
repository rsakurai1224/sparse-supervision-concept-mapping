# Biomedical concept mapping with sparse supervision

Code collected for the latest `fugw/paper_methods_report/manuscripts.tex` and
`supp.tex`. This release preserves the historical `fugw/` hierarchy so cross-script
imports work. See [pipeline map](docs/PIPELINES.md) and [access policy](docs/DATA_ACCESS.md).

This is a code release, not a complete data archive. Proprietary inputs, mapping
rows, LLM requests/responses, embeddings, fitted models and experiment outputs
are excluded. Exact manuscript numbers require the archived inputs and run
configurations; a fresh run with current model/API versions is not guaranteed to
recreate them. Original READMEs within pipeline folders are historical notes and
may describe superseded model counts; the two latest TeX files define the final
reported scope.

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

## Publication

Initialize Git only in this clean directory, not the old 147 GB working archive.
Run `python tools/check_release.py` and inspect its report before committing.
No GitHub repository or remote is created by this bundle. No source-code licence
is assigned here: the authors must choose one after confirming ownership and
third-party obligations. Data-provider terms apply separately.
