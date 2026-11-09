#!/usr/bin/env python3
"""Conditional split-seed uncertainty on the prespecified five-model matched subset."""
from pathlib import Path
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[name]='1'
import argparse,json,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
MODELS=['BCmodernbertST','bgem3dense','clinicalmodernbert','modernbertST1','modernbertST2']
FEATURES=['pi','pi+C','pi+M','pi+C+M']
KEY=['cohort_seed','condition','alpha']
CONTRASTS={'C_given_pi':('pi','pi+C'),'M_given_pi':('pi','pi+M'),'C_given_piM':('pi+M','pi+C+M'),'M_given_piC':('pi+C','pi+C+M')}

def work(task):
    seed,conditions,out=task
    import run_simulation as sim
    sim.COMBINATIONS=FEATURES
    destination=Path(out)/f'seed{seed}.csv'
    if destination.exists(): return seed
    rows=[]
    for model in MODELS:
        for cohort,condition,alpha in conditions:
            folder=BASE/'results_by_model_convergence'/model/'runs'/model/f'cohort{int(cohort)}'/condition/f'alpha{alpha:g}'
            checkpoint=json.loads((folder/'checkpoint.json').read_text())
            path=folder/'candidates.csv'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=checkpoint['files']['candidates.csv']:raise ValueError(str(path))
            candidates=pd.read_csv(path)
            metrics,_,_=sim.evaluate(candidates,[seed],.4,.4,[.01,.1,1,10],3,dict(model=model,cohort_seed=cohort,condition=condition,alpha=alpha))
            rows.append(metrics)
    pd.concat(rows,ignore_index=True).to_csv(destination,index=False)
    return seed

def summarize(out,seeds):
    data=pd.concat([pd.read_csv(out/f'seed{s}.csv') for s in seeds],ignore_index=True)
    data.to_csv(out/'metrics.csv',index=False)
    valid=data[data.stage.eq('calibrated')&data.status.eq('completed')]
    # Common eligibility across models for each condition and seed, without replacement draws.
    keys=KEY+['label_seed']
    eligible=valid[valid.feature_set.eq('pi')].groupby(keys).model.nunique()
    common=set(eligible[eligible.eq(len(MODELS))].index)
    matched=valid[[tuple(v) in common for v in valid[keys].to_numpy()]]
    coverage=pd.DataFrame([dict(seed=s,conditions=sum(k[-1]==s for k in common)) for s in seeds])
    coverage.to_csv(out/'coverage.csv',index=False)
    # Fix condition set across ALL seeds to avoid seed-dependent condition weighting.
    counts=matched[matched.model.eq(MODELS[0])&matched.feature_set.eq('pi')].groupby(KEY).label_seed.nunique()
    fixed=set(counts[counts.eq(len(seeds))].index)
    matched=matched[[tuple(v) in fixed for v in matched[KEY].to_numpy()]]
    matched.to_csv(out/'matched_metrics.csv',index=False)
    if not fixed: raise ValueError('No conditions eligible across all seeds/models')
    means=matched.groupby(['model','label_seed','feature_set'])[['brier','log_loss']].mean().reset_index()
    means.to_csv(out/'seed_feature_means.csv',index=False)
    rows=[];rng=np.random.default_rng(20261019)
    indices=rng.integers(0,len(seeds),size=(10000,len(seeds)))
    def interval(values):
        x=np.asarray(values)
        lo,hi=np.quantile(x[indices].mean(axis=1),[.025,.975])
        qlo,qhi=np.quantile(x,[.025,.975])
        return dict(mean=x.mean(),mean_ci_low=lo,mean_ci_high=hi,split_p025=qlo,split_p975=qhi,n_seeds=len(x))
    for (model,feature),g in means.groupby(['model','feature_set']):
        for metric in ['brier','log_loss']:rows.append(dict(model=model,quantity=feature,metric=metric,**interval(g.sort_values('label_seed')[metric])))
    for model,g in means.groupby('model'):
        for contrast,(before,after) in CONTRASTS.items():
            for metric in ['brier','log_loss']:
                p=g.pivot(index='label_seed',columns='feature_set',values=metric).sort_index()
                rows.append(dict(model=model,quantity=contrast,metric=metric,**interval(p[before]-p[after])))
    summary=pd.DataFrame(rows);summary.to_csv(out/'intervals.csv',index=False)
    manifest=dict(seeds=seeds,original_conditions=24,fixed_conditions=len(fixed),models=MODELS,bootstrap_seed=20261019,bootstrap_repetitions=10000,scope='Conditional on cached FUGW outputs, cohort101 and common valid subset. Random split and CV seed varied jointly. No FUGW/embedding rerun. Not a population or concept-cohort confidence interval.',fixed_condition_keys=[list(k) for k in sorted(fixed)])
    (out/'design.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# 分割seed反復による95%区間','',f'学習・評価分割と内部CVのseedを{len(seeds)}通り（{min(seeds)}–{max(seeds)}）変更。学習96件、評価96件。元の24条件から、全seed・全5モデルで回帰が成立する{len(fixed)}条件を固定して等重み平均。少数クラス不足は再抽選しない。','', '平均の95%信頼区間はseed単位の対応付きbootstrap（10,000回、percentile法）。条件・モデル・特徴量をまとめて同じseedを再抽出する。split_p025/p975は単一分割の性能変動の95%範囲であり、平均の信頼区間とは異なる。','', '概念集合はcohort101のみ。固定済みFUGW候補に条件付けた分割の不確実性であり、概念集合・置換文章・埋め込み・FUGWの変動や数値失敗、母集団への一般化を含まない。全モデル・全seedで成立する条件の選択による偏りがあり、多重比較補正なし。','', '|モデル|特徴量|平均Brier|平均の95% CI|','|---|---|---:|---|']
    for _,r in summary[(summary.metric=='brier')&summary.quantity.isin(FEATURES)].iterrows():lines.append(f'|{r.model}|{r.quantity}|{r["mean"]:.6f}|[{r.mean_ci_low:.6f}, {r.mean_ci_high:.6f}]|')
    lines+=['','正の追加効果はBrier低下（改善）を表す。','','|モデル|追加効果|平均Brier改善|平均の95% CI|','|---|---|---:|---|']
    for _,r in summary[(summary.metric=='brier')&~summary.quantity.isin(FEATURES)].iterrows():lines.append(f'|{r.model}|{r.quantity}|{r["mean"]:.6f}|[{r.mean_ci_low:.6f}, {r.mean_ci_high:.6f}]|')
    (out/'summary_ja.md').write_text('\n'.join(lines)+'\n')
    print(summary[summary.metric.eq('brier')].to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--n-seeds',type=int,default=20);p.add_argument('--start-seed',type=int,default=1000);args=p.parse_args()
    out=BASE/'results_available/seed_confidence_intervals';out.mkdir(parents=True,exist_ok=True)
    conditions=list(pd.read_csv(BASE/'results_available/report_five_models/matched_success_paired_condition_gains.csv')[KEY].drop_duplicates().itertuples(index=False,name=None))
    seeds=list(range(args.start_seed,args.start_seed+args.n_seeds))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed in pool.map(work,[(s,conditions,str(out)) for s in seeds]):print('completed seed',seed,flush=True)
    summarize(out,seeds)
if __name__=='__main__':main()
