#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 "$SCRIPT_DIR/plot_strict_mapping_by_embedding.py" \
 --root-dir "${SAMPLE_SWEEP_DIR:-llmjudge_openai_sample_frac_sweep}" \
 --output-dir "${FIGURE_DIR:-strict_embedding_figures}" "$@"
