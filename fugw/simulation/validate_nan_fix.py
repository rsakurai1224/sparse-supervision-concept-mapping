#!/usr/bin/env python3
"""Check every cached model/condition/alpha with the corrected feature scale."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,time
import numpy as np
import pandas as pd
from run_simulation import fugw_candidates,text_key,sha
BASE=Path(__file__).resolve().parent

def run(task):
    model,record,alpha,out=task
    folder=Path(out)/model/f'cohort{record["cohort_seed"]}'/record['condition']/f'alpha{alpha:g}'
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'validation.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if saved.get('script_sha256')==sha(BASE/'run_simulation.py'):return saved
    start=time.monotonic()
    embeddings=np.load(BASE/'embeddings'/model/'embeddings.npz',allow_pickle=False)
    lookup=dict(zip(embeddings['text_keys'],embeddings['vectors']))
    source=pd.read_csv(record['source'],sep='\t',keep_default_na=False)
    target=pd.read_csv(record['target'],sep='\t',keep_default_na=False)
    xs=np.stack([lookup[text_key(t)] for t in source.text]);yt=np.stack([lookup[text_key(t)] for t in target.text])
    result=dict(model=model,cohort_seed=record['cohort_seed'],condition=record['condition'],alpha=alpha,script_sha256=sha(BASE/'run_simulation.py'))
    try:
        candidates,info=fugw_candidates(xs,yt,source.concept_ui.to_numpy(),target.concept_ui.to_numpy(),alpha,1,.001,10,1000,1e-6,1e-8,1e-8)
        assert np.isfinite(candidates[['pi_score','c_source','m_source']]).all().all()
        result.update(status='passed',**info)
    except Exception as e:result.update(status='failed',error=repr(e))
    result['elapsed_seconds']=time.monotonic()-start
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--all-conditions',action='store_true',help='Validate all 27 conditions rather than the 3 full-definition failure stress conditions');args=p.parse_args()
    out=BASE/('nan_fix_validation_all' if args.all_conditions else 'nan_fix_validation');out.mkdir(exist_ok=True)
    models=[m for m in json.loads((BASE/'config/models.json').read_text()) if (BASE/'embeddings'/m/'embeddings.npz').exists()]
    design=pd.read_csv(BASE/'design/conditions.csv')
    if not args.all_conditions:design=design[design.condition.eq('definition_1')]
    conditions=design.to_dict('records')
    tasks=[(m,c,a,str(out)) for m in models for c in conditions for a in [0,.1,.5,.9]]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,t) for t in tasks]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows)%24==0:print(f'{len(rows)}/{len(tasks)}; failures={sum(r["status"]!="passed" for r in rows)}',flush=True)
    frame=pd.DataFrame(rows).sort_values(['model','cohort_seed','condition','alpha']);frame.to_csv(out/'summary.csv',index=False)
    status=dict(total=len(tasks),passed=int(frame.status.eq('passed').sum()),failed=int(frame.status.ne('passed').sum()),models=models,feature_normalization='column_unit_energy',rho=1,epsilon=.001,nits_bcd=10,nits_uot=1000,tol_uot=1e-6,tol_bcd=1e-8,tol_loss=1e-8,script_sha256=sha(BASE/'run_simulation.py'),scope=('All 27 text conditions' if args.all_conditions else 'Full-definition stress conditions across all 3 cohorts')+' x 4 alphas for cached models. FUGW validation only, not classifier refitting or proof of convergence.')
    (out/'completion.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status,indent=2),flush=True)
    if status['failed']:raise SystemExit(1)
if __name__=='__main__':main()
