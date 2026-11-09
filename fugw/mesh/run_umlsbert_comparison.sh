#!/usr/bin/env bash
# Run on a host with network access and write access to the selected HF cache.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"

mesh_model_python="${MESH_MODEL_PYTHON:-python}"
mesh_analysis_python="${MESH_ANALYSIS_PYTHON:-python}"
mesh_hf_cache="${MESH_HF_CACHE:-/media/NAS/cache/huggingface/hub}"
mesh_device="${MESH_DEVICE:-cuda:0}"
read -r -a mesh_gpu_ids <<< "${MESH_GPUS:-1 2 3}"
mesh_threads="${MESH_THREADS:-16}"
mesh_jobs="${MESH_JOBS:-16}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mesh-umlsbert-matplotlib}"

mesh_snapshot="$("$mesh_model_python" - "$mesh_hf_cache" <<'PY'
import sys
from huggingface_hub import snapshot_download
options = dict(repo_id='GanjinZero/UMLSBert_ENG', cache_dir=sys.argv[1],
               allow_patterns=['*.json', '*.txt', '*.model', '*.safetensors', '*.bin'])
try:
    snapshot = snapshot_download(**options, local_files_only=True)
except Exception:
    snapshot = snapshot_download(**options)
print(snapshot)
PY
)"

if ! "$mesh_analysis_python" - <<'PY'
import json
from pathlib import Path
import numpy as np
p=Path('mesh/embeddings/umlsbert')
try:
    metadata=json.loads((p/'metadata.json').read_text())
    assert metadata['status']=='completed'
    for name in ['preferred_term','definition']:
        a=np.load(p/(name+'.npy'),mmap_mode='r')
        assert a.shape==(30960,768) and np.isfinite(a).all()
except (OSError,ValueError,KeyError,AssertionError):
    raise SystemExit(1)
PY
then
  "$mesh_model_python" mesh/prepare_umlsbert_comparison.py embed \
    --model-dir "$mesh_snapshot" --device "$mesh_device" --threads "$mesh_threads"
fi
if ! "$mesh_analysis_python" - <<'PY'
from pathlib import Path
p=Path('mesh/input/umlsbert')
for ratio in ['0_2','0_4','0_6','0_8','1_0']:
    for side in ['source','target']:
        for kind in ['index','feat','dist']:
            f=p/f'{kind}_{side}_truepairs{ratio}.csv'
            if not f.is_file() or f.stat().st_size==0:
                raise SystemExit(1)
if list(p.glob('*.part')):raise SystemExit(1)
PY
then
  "$mesh_model_python" mesh/prepare_umlsbert_comparison.py inputs
fi
"$mesh_model_python" mesh/prepare_umlsbert_comparison.py mappings \
  --device "$mesh_device" --gpus "${mesh_gpu_ids[@]}" --threads "$mesh_threads"

# Use the Python selected by the activated conda environment.
"$mesh_analysis_python" mesh/compare_additional_embeddings.py \
  --model umlsbert --n-jobs "$mesh_jobs"
"$mesh_analysis_python" mesh/validate_additional_embeddings.py --model umlsbert

printf 'Completed. Results: %s/mesh/embedding_comparison/umlsbert/README.md\n' "$project_root"
