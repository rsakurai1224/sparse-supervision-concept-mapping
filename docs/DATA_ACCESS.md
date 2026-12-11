# Data access and repository boundaries

GitHub repository visibility controls read access for the entire repository.
CODEOWNERS, branches, directory names, Unix chmod and .gitignore do not make a
folder private inside a public repository. Use two separate repositories or keep
licensed data outside Git:

* The code release includes the submission PDFs and LaTeX, figures, analysis
  code, code-only notebooks, the seven-embedding model inventory, aggregate
  numerical summaries, audit records and source checksums.
* Restricted storage/private repository: Pharmaprojects exports and any derived
  dictionaries, gene–trait tables, embeddings, candidate rows, reference labels,
  LLM request/response logs, predictions and configurations containing such data.
  Restrict membership to users entitled under the Citeline agreement. Private
  GitHub storage itself does not establish permission to redistribute.

Official background:
https://docs.github.com/en/repositories/creating-and-managing-repositories/about-repositories
https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility

The Informa-related source directories in this public bundle contain algorithms,
not the proprietary dataset. The shared global trait dictionary also contains
Informa terms and is excluded, even when another dataset uses its integer IDs.
The threshold table records pooled counts by cutoff and probability variant.
Other summary tables report metrics by model, training fraction or experimental
condition. Candidate pairs, individual judgements and fit-level predictions stay
in the controlled archive. [Numerical summaries](../fugw/paper_methods_report/provenance)

Access requirements:

| Resource | How to obtain / requirement |
| --- | --- |
| Pharmaprojects June 2021 export | Citeline licence; exact input hash recorded locally |
| Saved g:Profiler conversion CSV | Archived conversion is needed for exact reproduction; redistribution terms need confirmation |
| Shared trait dictionary and indices | Controlled archive; global dictionary includes licensed-derived terms |
| GWAS release 2024-06-17 | NHGRI–EBI GWAS Catalog association download |
| MeSH 2026 Descriptor/Supplemental XML | NLM download, archived acquisition manifest |
| Embeddings/model revisions | Download public checkpoints at archived revisions; API keys supplied separately |
| Candidate labels and evaluation outputs | Controlled archive for Informa; assess derived-data rights before sharing |

Never upload the old repo/archive wholesale, including through Git LFS. LFS
changes storage, not access rights. A private branch in a public repository does
not protect data. If credentials were committed, rotate them; deletion from the
latest commit does not remove past copies. The release builder strips common
credential token formats, but this is not a guarantee that every secret or
licensing-sensitive item can be detected automatically.
