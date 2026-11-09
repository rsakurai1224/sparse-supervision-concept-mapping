#!/usr/bin/env python3
"""Reuse exact-text OpenAI vectors from the existing MeSH pipeline cache.
Only identical model/dimension/normalization and no-instruction settings qualify.
Missing texts still require the original OPENAI_API_KEY-based API route.
"""
from pathlib import Path
import argparse,hashlib,json,sqlite3
import numpy as np
import pandas as pd
from embed_conditions import identity
BASE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-dir',type=Path,default=BASE.parent/'mesh/embeddings/openai');p.add_argument('--design-dir',type=Path,default=BASE/'design');p.add_argument('--output-dir',type=Path,default=BASE/'embeddings/openai');a=p.parse_args()
    registry=json.loads((BASE/'config/models.json').read_text())['openai'];meta=json.loads((a.source_dir/'metadata.json').read_text());settings=meta['settings']
    if settings['model']!=registry['model_id'] or settings['dimensions']!=registry['dimensions'] or settings['normalization']!='l2' or settings.get('instruction') is not None:raise ValueError('Source embedding settings differ')
    inventory=pd.read_csv(a.design_dir/'texts.tsv',sep='\t',keep_default_na=False);mapping=dict(zip(inventory.text,inventory.text_key));key=identity(registry,512)
    source=sqlite3.connect(f'file:{(a.source_dir/"cache.sqlite").resolve()}?mode=ro',uri=True)
    a.output_dir.mkdir(parents=True,exist_ok=True);destination=sqlite3.connect(a.output_dir/'cache.sqlite')
    destination.execute('CREATE TABLE IF NOT EXISTS embeddings (identity TEXT,text_key TEXT,vector BLOB,PRIMARY KEY(identity,text_key))')
    count=0
    for text,blob in source.execute('SELECT text,vector FROM vectors WHERE config=?',(meta['config_key'],)):
        if text not in mapping:continue
        v=np.frombuffer(blob,dtype='<f4')
        if v.shape!=(registry['dimensions'],) or not np.isfinite(v).all() or not np.isclose(np.linalg.norm(v),1,atol=1e-5):raise ValueError('Invalid cached vector')
        destination.execute('INSERT OR IGNORE INTO embeddings VALUES (?,?,?)',(key,mapping[text],blob));count+=1
    destination.commit();destination.close();source.close()
    provenance=dict(source=str(a.source_dir.resolve()),source_config_key=meta['config_key'],source_settings=settings,target_identity=key,matched_texts=count,inventory_texts=len(inventory),missing_api_texts=len(inventory)-count,policy='exact original text only; cached API embeddings not newly inferred')
    (a.output_dir/'cache_imports.json').write_text(json.dumps(provenance,indent=2)+'\n');print(json.dumps(provenance,indent=2))
if __name__=='__main__':main()
