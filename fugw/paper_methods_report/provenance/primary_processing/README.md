# Primary-processing reconstruction

This bundle reconstructs the historical Informa mapping vocabulary and GWAS
association table from the parent-directory data archive. It does not reconstruct
Informa `status_num`; those values differ between the two archived tables and
are not used in the manuscript's text-based mapping analysis.

From the repository root:

```bash
python paper_methods_report/provenance/primary_processing/reproduce_primary_tables.py \
  --data-dir /path/to/parent/data \
  --output-dir /tmp/primary_processing
```

Validated environment: Python 3, pandas 2.2.3, NumPy 2.1.2. See `validation.json`
for exact input filenames, SHA-256 checksums, counts and comparison results.
The script compares reconstructed Informa pairs against both archived versions,
compares all GWAS columns (weights with 1e-12 tolerance), and checks ordered
mapping dictionaries and global indices against the actual analysis inputs.
It needs to remain at this location within the repository to find those inputs.

The `*_source.txt` files preserve code cells from the original parent-directory
Jupyter notebooks without outputs. `notebook_sources.json` records hashes of
the original notebooks and input-generation script. These are historical evidence,
not clean executable pipelines: the Informa notebook overwrites variables, and
the GWAS notebook includes commented exports and an unassigned aggregation.
The executable reconstruction resolves only steps validated against archived data.

Raw inputs and reconstructed proprietary-derived tables are not bundled here.
The saved g:Profiler conversion table and shared dictionary/index files are
required inputs; recreating them from current services or a different collection
of source datasets may change gene symbols or global IDs. Access to Pharmaprojects
must be obtained from Citeline. Redistribution rights and a stable public deposit
of permitted inputs still require author confirmation before submission.
