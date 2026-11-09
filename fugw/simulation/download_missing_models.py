#!/usr/bin/env python3
"""Download the two missing original models on a connected host and bundle them.
The bundle contains a self-contained HF cache readable by embed_conditions.py.
No API credentials or model substitutions are used.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,tarfile,tempfile
MODELS={'clinicalbert':'emilyalsentzer/Bio_ClinicalBERT','umlsbert':'GanjinZero/UMLSBert_ENG'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=Path('simulation/model_transfer'))
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--bundle',type=Path,help='Optional .tar.gz containing self-contained cache and manifest')
    a=p.parse_args()
    from huggingface_hub import snapshot_download
    cache=a.output_dir/'hub';cache.mkdir(parents=True,exist_ok=True);manifest=[]
    for alias in a.models:
        repo_id=MODELS[alias]
        # Fetch configs/tokenizers and PyTorch weights; omit TensorFlow/Flax duplicates.
        snapshot=Path(snapshot_download(repo_id,cache_dir=str(a.output_dir/'download_cache'),
            allow_patterns=['*.json','*.txt','*.model','*.safetensors','*.bin']))
        revision=snapshot.name;repo=cache/('models--'+repo_id.replace('/','--'));dest=repo/'snapshots'/revision
        dest.mkdir(parents=True,exist_ok=True)
        # Dereference HF blob links so the exported cache is portable by itself.
        shutil.copytree(snapshot,dest,dirs_exist_ok=True,symlinks=False)
        if not (dest/'config.json').is_file() or not any((dest/x).is_file() for x in ['model.safetensors','pytorch_model.bin','model.safetensors.index.json','pytorch_model.bin.index.json']):raise RuntimeError(f'Incomplete weights: {repo_id}')
        (repo/'refs').mkdir(exist_ok=True);(repo/'refs/main').write_text(revision+'\n')
        files={str(f.relative_to(dest)):sha(f) for f in sorted(dest.rglob('*')) if f.is_file()}
        manifest.append(dict(alias=alias,model_id=repo_id,revision=revision,files=files))
        print(f'Downloaded {alias}: {repo_id}@{revision}',flush=True)
        (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if a.bundle:
        a.bundle.parent.mkdir(parents=True,exist_ok=True)
        with tarfile.open(a.bundle,'w:gz',compresslevel=1) as archive:
            archive.add(cache,arcname='hub');archive.add(a.output_dir/'manifest.json',arcname='manifest.json')
        print('Bundle:',a.bundle,'sha256:',sha(a.bundle),flush=True)
    print('On the experiment host, point --hf-cache-dir at:',cache.resolve())
if __name__=='__main__':main()
