"""Audit label coverage and evaluate the full alpha grid with one reference judge.

No API calls. Original data and analyses remain unchanged.
"""
from pathlib import Path
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name] = '1'
import argparse
import json
import sys
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEST = Path(__file__).resolve().parent/'alpha0_extension'
sys.path.insert(0,str(ROOT/'informa_gwascatalog'))
import run_mesh_style_analysis as engine
ORIGINAL_READ = engine.read_input


def prepare():
    DEST.mkdir(exist_ok=True)
    cache = ROOT/'informa_gwascatalog_claude/claude_judge_comparison'
    pairs = pd.read_csv(cache/'unique_pairs.csv',keep_default_na=False)
    claude = pd.read_csv(cache/'claude_labels.csv',keep_default_na=False)
    valid = claude[claude.relation.isin(['yes','related','no']) &
                   claude.status_type.astype(str).isin(['0','0.0',''])]
    assert set(valid.judge_model) == {'claude-opus-4-5'}
    joined = pairs.merge(valid[['pair_id','relation']],on='pair_id',how='left',validate='one_to_one')
    opus = {(r.source_label,r.target_label): r.relation for r in joined.itertuples()
            if r.relation in ['yes','related','no']}
    openai = {(r.source_label,r.target_label): r.openai_consensus for r in pairs.itertuples()
              if r.openai_consensus in ['yes','related','no']}
    records=[];missing_opus={};missing_openai={};coverage=[]
    for path in sorted((ROOT/'informa_gwascatalog/output').glob('alpha*/*_features.csv')):
        alpha,rho,eps = path.parent.name.split('_')
        a,r,e = float(alpha[5:]),float(rho[3:]),float(eps[3:])
        if a not in [0,.1,.5,.9] or r not in [1,10,50] or e not in [.001,.0001,.00001]:
            continue
        model=path.name.split('Informa_',1)[1].split('_features',1)[0]
        frame=pd.read_csv(path,keep_default_na=False)
        relations=[];nmissing_openai=0
        for s,t in zip(frame.source_label,frame.target_label):
            key=(s,t);relation=opus.get(key,'');relations.append(relation)
            if not relation:missing_opus[key]=missing_opus.get(key,0)+1
            if key not in openai:
                nmissing_openai+=1
                missing_openai[key]=missing_openai.get(key,0)+1
        frame['relation']=relations
        frame['reference_origin']='existing_claude_opus_4_5_exact_ordered_pair'
        destination=DEST/'judged'/path.parent.name/path.name.replace('.csv','_llmjudge_claude.csv')
        destination.parent.mkdir(parents=True,exist_ok=True);frame.to_csv(destination,index=False)
        records.append(dict(path=str(destination),sha256=engine.digest(destination),embedding=model,
                            pattern=path.parent.name,alpha=a,rho=r,epsilon=e))
        coverage.append(dict(pattern=path.parent.name,embedding=model,alpha=a,total=len(frame),
                             opus_unresolved=len(frame)-sum(bool(x) for x in relations),
                             openai_not_unanimously_available=nmissing_openai,
                             original_path=str(path),original_sha256=engine.digest(path)))
    assert len(records)==288
    pd.DataFrame(coverage).to_csv(DEST/'label_coverage.csv',index=False)
    for name,missing in [('opus_unresolved',missing_opus),('openai_pending',missing_openai)]:
        pd.DataFrame([dict(source_label=s,target_label=t,occurrences=n) for (s,t),n in sorted(missing.items())]).to_csv(DEST/f'{name}_pairs.csv',index=False)
    (DEST/'inputs.json').write_text(json.dumps(records,indent=2))
    (DEST/'label_provenance.json').write_text(json.dumps(dict(
        judge='claude-opus-4-5',input_sources={str(p):engine.digest(p) for p in [cache/'unique_pairs.csv',cache/'claude_labels.csv']},
        transfer='exact ordered source/target strings; one existing valid Opus answer per unique pair',
        n_unique_unresolved=len(missing_opus),exclusion='unresolved relations excluded before fixed-seed splits; never assigned negative',
        comparability='all alphas use one judge; do not pool with previous OpenAI-reference results; row splits can differ after unresolved-row exclusion'),indent=2))
    print(pd.DataFrame(coverage).groupby('alpha')[['total','opus_unresolved','openai_not_unanimously_available']].sum().to_string(),flush=True)
    return records


def broad_read(path):
    frame,audit=ORIGINAL_READ(path)
    frame['reference_label']=frame.relation.str.strip().str.lower().isin(['yes','related']).astype(int)
    return frame,audit


def task(payload):
    policy,item=payload
    config=json.loads((ROOT/'informa_gwascatalog/mesh_style_analysis/config.json').read_text())
    config.update(output_dir=DEST/policy,stages=['fractions'],sample_fracs=[.05])
    engine.read_input=broad_read if policy=='broad' else ORIGINAL_READ
    records,audit=engine.run_input((SimpleNamespace(**config),item))
    for row in records:row['reference_policy']=policy
    return records


def evaluate():
    items=json.loads((DEST/'inputs.json').read_text())
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=[row for result in pool.map(task,[(policy,item) for policy in ['strict','broad'] for item in items]) for row in result]
    frame=pd.DataFrame(rows);frame.to_csv(DEST/'metrics.csv',index=False)
    good=frame[(frame.status=='completed') & ((frame.learner=='raw_pi') | (frame.stage=='calibrated'))]
    metrics=['precision_at_10','roc_auc']
    avg=good.groupby(['reference_policy','alpha','embedding','pattern','learner'])[metrics].mean().reset_index()
    avg.to_csv(DEST/'by_condition.csv',index=False)
    result=avg.groupby(['reference_policy','alpha','learner'])[metrics].mean()
    result.to_csv(DEST/'by_alpha.csv');print(result.to_string(),flush=True)
    avg.groupby(['reference_policy','alpha','embedding','learner'])[metrics].mean().to_csv(DEST/'by_alpha_embedding.csv')
    frame[frame.status!='completed'].to_csv(DEST/'unavailable_fits.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','evaluate'])
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:evaluate()
