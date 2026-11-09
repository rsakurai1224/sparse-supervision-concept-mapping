"""Matched MeSH ablation (5%) and label-fraction comparison (5/10/20/40%)."""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import argparse,json,re
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import compare_feature_combinations as ablation
from compare_sample_fractions import make_split

BASE=Path(__file__).resolve().parent
COMBINATIONS=ablation.COMBINATIONS.copy()


def task(payload):
    args,config,item=payload
    ablation.COMBINATIONS=COMBINATIONS.copy()
    args.sample_fracs=[.05]
    records=ablation.run_input((args,config,item))
    ablation.COMBINATIONS={'pi+C+M':COMBINATIONS['pi+C+M']}
    args.sample_fracs=[.1,.2,.4]
    records.extend(ablation.run_input((args,config,item)))
    return records


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=['bgem3','umlsbert'])
    p.add_argument('--n-jobs',type=int,default=16);a=p.parse_args()
    source=BASE/'output'/a.model;output=BASE/'embedding_comparison'/a.model
    split=output/'splits';split.mkdir(parents=True,exist_ok=True)
    original=json.loads((BASE/'sample_frac_experiments/openai/config.json').read_text())
    config=dict(original,root_dir=str(source),output_dir=str(split))
    ablation.atomic_json(config,split/'config.json')
    items=[]
    for path in sorted(source.glob('alpha*/feat_source_truepairs*_to_feat_target_truepairs*.csv')):
        if not re.fullmatch(r'feat_source_(truepairs[01]_[02468])_to_feat_target_\1\.csv',path.name):
            continue
        alpha,rho,eps=path.parent.name.split('_')
        if float(rho[3:])==.1 or float(eps[3:])==.01:continue
        frame=pd.read_csv(path)
        assert len(frame)==15480 and set(['pi_score','c_source','m_source'])<=set(frame)
        frame.insert(0,'index',np.arange(len(frame)))
        evaluation,_=make_split(len(frame),config['eval_frac'],config['eval_seed'],config['seeds'],config['sample_fracs'])
        destination=split/path.parent.name/path.stem
        ablation.atomic_csv(pd.DataFrame({'index':evaluation}),destination/'evaluation_indices.csv')
        ablation.atomic_csv(frame.iloc[evaluation],destination/'evaluation_labels.csv')
        ratio=path.stem.split('feat_source_',1)[1].split('_to_',1)[0]
        items.append(dict(path=str(path),sha256=ablation.digest(path),truepairs=ratio))
    assert len(items)==180, f'Expected 180 input conditions, found {len(items)}'
    args=SimpleNamespace(experiment_dir=split,output_dir=output/'runs',seeds=config['seeds'],
        sample_fracs=[.05],cv_folds=5,cv_seed=2026,cs=np.logspace(-4,4,10).tolist(),
        class_weight='balanced',precision_ks=[10,50,100])
    provenance=dict(embedding=a.model,inputs=items,split_config=config,settings=vars(args),
        feature_ablation_fraction=.05,fraction_comparison_features='pi+C+M',
        script_sha256=ablation.digest(__file__),shared_code_sha256=ablation.digest(ablation.__file__))
    provenance=json.loads(json.dumps(provenance,default=str))
    previous=output/'config.json'
    if previous.exists():assert json.loads(previous.read_text())==provenance
    ablation.atomic_json(provenance,previous)
    print(f'{a.model}: 180 conditions x 5 seeds; 7 feature subsets at 5%; pi+C+M at 10/20/40%',flush=True)
    with ProcessPoolExecutor(max_workers=a.n_jobs) as pool:
        records=[row for result in pool.map(task,[(args,config,item) for item in items]) for row in result]
    summary=pd.DataFrame(records)
    ablation.atomic_csv(summary,output/'evaluation_summary.csv')
    metrics=['precision_at_10','roc_auc','ap','brier','log_loss']
    selected=summary[(summary.stage=='calibrated')|(summary.model=='raw_pi')]
    means=selected.groupby(['input_file','pattern','truepairs','sample_frac','model'])[metrics].mean().reset_index()
    means['alpha']=means.pattern.str.extract(r'alpha([^_]+)_').astype(float)
    ablation.atomic_csv(means,output/'seed_averaged_metrics.csv')
    means.groupby(['sample_frac','model'])[metrics].mean().to_csv(output/'overall.csv')
    means.groupby(['sample_frac','alpha','model'])[metrics].mean().to_csv(output/'by_alpha.csv')
    means.groupby(['sample_frac','truepairs','model'])[metrics].mean().to_csv(output/'by_overlap.csv')
    print(means.groupby(['sample_frac','model'])[metrics].mean().to_string(),flush=True)
    ablation.atomic_json(dict(status='completed',n_inputs=180,n_seeds=5,
                             n_fitted_models=9000,n_metric_rows=len(summary)),output/'completion.json')


if __name__=='__main__':main()
