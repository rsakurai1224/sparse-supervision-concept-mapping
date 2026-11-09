"""Reanalyse using six valid retry answers while preserving old split membership."""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import json
import hashlib
from types import SimpleNamespace
import numpy as np
import pandas as pd
import evaluate_alpha0 as base

OLD=base.DEST
NEW=OLD/'with_retry_successes'
ROOT=base.ROOT
ORIGINAL_SPLIT=base.engine.make_split


def uniform(pattern,embedding,row_id,seed,role):
    raw=f'{pattern}|{embedding}|{row_id}|{seed}|{role}'.encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8],'big')/2**64


def prepare():
    NEW.mkdir(exist_ok=True)
    retry_path=OLD/'opus16_retry/retry_labels.csv'
    retry=pd.read_csv(retry_path,keep_default_na=False)
    valid=retry[retry.relation.isin(['yes','related','no']) &
                retry.status_type.astype(str).isin(['0','0.0']) & retry.stop_reason.eq('end_turn')]
    assert len(valid)==6
    lookup={(r.source_label,r.target_label):r.relation for r in valid.itertuples()}
    inputs=[];coverage=[];restored=[]
    for item in json.loads((OLD/'inputs.json').read_text()):
        frame=pd.read_csv(item['path'],keep_default_na=False);n=0
        for i,row in frame.iterrows():
            pair=(row.source_label,row.target_label)
            if pair not in lookup:continue
            assert row.relation==''
            frame.loc[i,'relation']=lookup[pair]
            frame.loc[i,'reference_origin']='opus4_5_retry_success'
            restored.append(dict(pattern=item['pattern'],embedding=item['embedding'],row_id=i,
                                 source_label=pair[0],target_label=pair[1],relation=lookup[pair]))
            n+=1
        path=NEW/'judged'/item['pattern']/Path(item['path']).name
        path.parent.mkdir(parents=True,exist_ok=True);frame.to_csv(path,index=False)
        new=dict(item,path=str(path),sha256=base.engine.digest(path));inputs.append(new)
        coverage.append(dict(alpha=item['alpha'],pattern=item['pattern'],embedding=item['embedding'],
            total=len(frame),valid=int(frame.relation.isin(['yes','related','no']).sum()),
            excluded=int((~frame.relation.isin(['yes','related','no'])).sum()),restored=n))
    c=pd.DataFrame(coverage);assert c.restored.sum()==38 and c.excluded.sum()==341
    c.to_csv(NEW/'coverage.csv',index=False)
    pd.DataFrame(restored).to_csv(NEW/'restored_occurrences.csv',index=False)
    (NEW/'inputs.json').write_text(json.dumps(inputs,indent=2))
    config=json.loads((ROOT/'informa_gwascatalog/mesh_style_analysis/config.json').read_text())
    config.update(inputs=inputs,stages=['fractions'],sample_fracs=[.05],judge='claude-opus-4-5',
        retry_labels_sha256=base.engine.digest(retry_path),output_dir=str(NEW),
        split_policy='Preserve every previous train/eval row ID; newly restored rows assigned by SHA256 uniform '
        'hash with eval probability .2 (seed 2026), then per-seed training probability .05/.8 if not evaluation. '
        'Nominal fractions remain 20% evaluation / 5% training; realized counts can change by restored-row assignment.',
        source_script_sha256=base.engine.digest(__file__))
    (NEW/'evaluation_config.json').write_text(json.dumps(config,indent=2))
    print(c.groupby('alpha')[['total','valid','excluded','restored']].sum().to_string(),flush=True)


def task(payload):
    policy,item=payload
    config=json.loads((NEW/'evaluation_config.json').read_text())
    config.update(output_dir=NEW/policy)
    base.engine.read_input=base.broad_read if policy=='broad' else base.ORIGINAL_READ
    frame,_=base.engine.read_input(Path(item['path']))
    position={row_id:i for i,row_id in enumerate(frame.row_id)}
    old_folder=OLD/policy/'runs'/item['embedding']/item['pattern']
    previous=pd.read_csv(old_folder/'evaluation_labels.csv')
    old_input=OLD/'judged'/item['pattern']/Path(item['path']).name
    old_frame=pd.read_csv(old_input,keep_default_na=False)
    restored=sorted(set(frame.row_id)-set(old_frame.index[old_frame.relation.isin(['yes','related','no'])]))

    def fixed_split(n,eval_frac,eval_seed,seeds,fractions):
        assert n==len(frame) and fractions==[.05]
        extra_eval=[r for r in restored if uniform(item['pattern'],item['embedding'],r,eval_seed,'eval')<eval_frac]
        eval_rows=set(previous.row_id)|set(extra_eval)
        evaluation=np.asarray(sorted(position[r] for r in eval_rows),dtype=int)
        training={}
        for seed in seeds:
            old_train=pd.read_csv(old_folder/f'seed{seed}/frac0.05/training_labels.csv').row_id
            extra=[r for r in restored if r not in eval_rows and
                   uniform(item['pattern'],item['embedding'],r,seed,'train')<.05/(1-eval_frac)]
            rows=set(old_train)|set(extra)
            assert not rows.intersection(eval_rows)
            training[(seed,.05)]=np.asarray(sorted(position[r] for r in rows),dtype=int)
        return evaluation,training

    base.engine.make_split=fixed_split
    rows,_=base.engine.run_input((SimpleNamespace(**config),item))
    for row in rows:row['reference_policy']=policy
    return rows


if __name__=='__main__':
    prepare()
    base.DEST=NEW
    base.task=task
    base.evaluate()
