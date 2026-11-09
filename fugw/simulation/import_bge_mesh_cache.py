#!/usr/bin/env python3
"""Reuse exact BGE-M3 texts from reference MeSH cache after revision/length checks."""
from pathlib import Path
import json,sqlite3
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from embed_conditions import identity,resolve_snapshot
BASE=Path(__file__).resolve().parent

def main():
    source_dir=BASE.parent/'mesh/embeddings/bgem3';target=BASE/'embeddings/bgem3dense';target.mkdir(parents=True,exist_ok=True)
    config=json.loads((BASE/'config/models.json').read_text())['bgem3dense'];meta=json.loads((source_dir/'metadata.json').read_text());settings=meta['settings']
    snapshot=Path(resolve_snapshot(config,BASE/'cache/huggingface/hub',config.get('revision'),True))
    if settings['model']!=config['model_id'] or settings['revision']!=snapshot.name or settings['normalization']!='l2' or settings.get('fp16') or settings.get('instruction') is not None:raise ValueError('Cached BGE settings differ')
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    inventory=pd.read_csv(BASE/'design/texts.tsv',sep='\t',keep_default_na=False);keys=dict(zip(inventory.text,inventory.text_key));key=identity(config,512)
    source=sqlite3.connect(f'file:{source_dir/"cache.sqlite"}?mode=ro',uri=True)
    matched=[(text,blob) for text,blob in source.execute('SELECT text,vector FROM vectors WHERE config=?',(meta['config_key'],)) if text in keys]
    lengths=[len(x) for x in tokenizer([t for t,_ in matched],truncation=False,padding=False)['input_ids']]
    destination=sqlite3.connect(target/'cache.sqlite');destination.execute('CREATE TABLE IF NOT EXISTS embeddings (identity TEXT,text_key TEXT,vector BLOB,PRIMARY KEY(identity,text_key))')
    count=0
    for (text,blob),length in zip(matched,lengths):
        if length>512:continue
        v=np.frombuffer(blob,dtype='<f4')
        if v.shape!=(1024,) or not np.isfinite(v).all() or not np.isclose(np.linalg.norm(v),1,atol=1e-5):raise ValueError('Invalid cached vector')
        destination.execute('INSERT OR IGNORE INTO embeddings VALUES (?,?,?)',(key,keys[text],blob));count+=1
    destination.commit();total=destination.execute('SELECT count(*) FROM embeddings WHERE identity=?',(key,)).fetchone()[0];destination.close();source.close()
    provenance=dict(source_dir=str(source_dir),source_settings=settings,target_identity=key,snapshot_revision=snapshot.name,reused_exact_texts=count,matched_max_tokens=max(lengths),target_max_length=512,total_cached_texts=total,missing_texts=len(inventory)-total,policy='same FP32 model/revision, same normalization/no instruction; all reused inputs below both token limits')
    (target/'cache_imports.json').write_text(json.dumps(provenance,indent=2)+'\n');print(json.dumps(provenance,indent=2))
if __name__=='__main__':main()
