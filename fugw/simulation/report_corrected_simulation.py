#!/usr/bin/env python3
"""Recompute all corrected FUGW conditions and paired split-seed intervals."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,time,hashlib
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
FEATURES=['pi','pi+C','pi+M','pi+C+M']
KEY=['cohort_seed','condition','alpha']
CONTRASTS={'C_given_pi':('pi','pi+C'),'M_given_pi':('pi','pi+M'),'C_given_piM':('pi+M','pi+C+M'),'M_given_piC':('pi+C','pi+C+M')}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def run(task):
    model,record,alpha,seeds,out=task
    import run_simulation as sim
    sim.COMBINATIONS=FEATURES
    folder=Path(out)/'runs'/model/f'cohort{record["cohort_seed"]}'/record['condition']/f'alpha{alpha:g}'
    folder.mkdir(parents=True,exist_ok=True);checkpoint=folder/'checkpoint.json'
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_text())
        if all(sha(folder/n)==v for n,v in saved['files'].items()):return dict(status='completed',model=model)
    context=dict(model=model,cohort_seed=record['cohort_seed'],condition=record['condition'],alpha=alpha)
    start=time.monotonic()
    try:
        embeddings=np.load(BASE/'embeddings'/model/'embeddings.npz',allow_pickle=False)
        lookup=dict(zip(embeddings['text_keys'],embeddings['vectors']))
        for side in ['source','target']:
            if sha(record[side])!=record[side+'_sha256']:raise ValueError('Text input hash changed')
        source=pd.read_csv(record['source'],sep='\t',keep_default_na=False);target=pd.read_csv(record['target'],sep='\t',keep_default_na=False)
        xs=np.stack([lookup[sim.text_key(t)] for t in source.text]);yt=np.stack([lookup[sim.text_key(t)] for t in target.text])
        candidates,info=sim.fugw_candidates(xs,yt,source.concept_ui.to_numpy(),target.concept_ui.to_numpy(),alpha,1,.001,10,1000,1e-6,1e-8,1e-8)
        if not np.isfinite(candidates[['pi_score','c_source','m_source']]).all().all():raise ValueError('Non-finite candidate features')
        candidates.to_csv(folder/'candidates.csv',index=False)
        metrics,_,fits=sim.evaluate(candidates,seeds,.4,.4,[.01,.1,1,10],3,{**context,**{k:v for k,v in info.items() if k in ['candidate_positive_rate','geometry_spearman','loss_total']}})
        metrics.to_csv(folder/'metrics.csv',index=False);fits.to_csv(folder/'fits.csv',index=False)
        info.update(elapsed_seconds=time.monotonic()-start,**context)
        (folder/'diagnostics.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        checkpoint.write_text(json.dumps(dict(files={n:sha(folder/n) for n in ['candidates.csv','metrics.csv','fits.csv','diagnostics.json']}),indent=2)+'\n')
        return dict(status='completed',model=model)
    except Exception as e:
        failure=dict(status='failed',error=repr(e),**context)
        (folder/'failure.json').write_text(json.dumps(failure,indent=2)+'\n');return failure

def summarize(out,models,seeds):
    frames=[];diagnostics=[]
    for checkpoint in sorted((out/'runs').rglob('checkpoint.json')):
        saved=json.loads(checkpoint.read_text())
        for name,digest in saved['files'].items():
            if sha(checkpoint.parent/name)!=digest:raise ValueError('Changed output')
        frames.append(pd.read_csv(checkpoint.parent/'metrics.csv'))
        diagnostics.append(json.loads((checkpoint.parent/'diagnostics.json').read_text()))
    data=pd.concat(frames,ignore_index=True);data.to_csv(out/'metrics.csv',index=False)
    diag=pd.DataFrame(diagnostics);diag.to_csv(out/'fugw_diagnostics.csv',index=False)
    valid=data[data.stage.eq('calibrated')&data.status.eq('completed')].copy()
    coverage=[]
    for model in models:
        g=data[data.model.eq(model)]
        p=valid[valid.model.eq(model)&valid.feature_set.eq('pi')]
        coverage.append(dict(model=model,fugw_conditions=len(diag[diag.model.eq(model)]),valid_condition_seed_groups=len(p),skipped_condition_seed_groups=int(g.stage.eq('unavailable').sum()/len(FEATURES)),candidate_prevalence=diag[diag.model.eq(model)].candidate_positive_rate.mean()))
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    # Primary: identical conditions for every seed/model/feature, without resampling labels.
    eligible=valid[valid.feature_set.eq('pi')].groupby(KEY).size()
    fixed=set(eligible[eligible.eq(len(models)*len(seeds))].index)
    if not fixed:raise ValueError('No common conditions across all models and seeds')
    matched=valid[[tuple(v) in fixed for v in valid[KEY].to_numpy()]]
    matched.to_csv(out/'matched_metrics.csv',index=False)
    # Model-specific coverage summaries are secondary, not cross-model rankings.
    own=[]
    for model,g in valid.groupby('model'):
        counts=g[g.feature_set.eq('pi')].groupby(KEY).size()
        own_fixed=set(counts[counts.eq(len(seeds))].index)
        subset=g[[tuple(v) in own_fixed for v in g[KEY].to_numpy()]]
        means=subset.groupby('feature_set')[['brier','log_loss','roc_auc','ap']].mean().reset_index()
        means['model']=model;means['conditions']=len(own_fixed);own.append(means)
    pd.concat(own,ignore_index=True).to_csv(out/'model_specific_feature_means.csv',index=False)
    seed_means=matched.groupby(['model','label_seed','feature_set'])[['brier','log_loss','roc_auc','ap']].mean().reset_index()
    seed_means.to_csv(out/'seed_feature_means.csv',index=False)
    rng=np.random.default_rng(20261019);draws=rng.integers(0,len(seeds),(10000,len(seeds)))
    def ci(values):
        x=np.asarray(values);lo,hi=np.quantile(x[draws].mean(axis=1),[.025,.975]);pl,ph=np.quantile(x,[.025,.975])
        return dict(mean=float(x.mean()),ci_low=float(lo),ci_high=float(hi),split_p025=float(pl),split_p975=float(ph),n_seeds=len(x))
    rows=[]
    for (model,feature),g in seed_means.groupby(['model','feature_set']):
        for metric in ['brier','log_loss','roc_auc','ap']:
            rows.append(dict(model=model,quantity=feature,metric=metric,**ci(g.sort_values('label_seed')[metric])))
    for model,g in seed_means.groupby('model'):
        for contrast,(before,after) in CONTRASTS.items():
            for metric in ['brier','log_loss']:
                pivot=g.pivot(index='label_seed',columns='feature_set',values=metric).sort_index()
                rows.append(dict(model=model,quantity=contrast,metric=metric,**ci(pivot[before]-pivot[after])))
    intervals=pd.DataFrame(rows);intervals.to_csv(out/'intervals.csv',index=False)
    # Paired effects by cohort/alpha; descriptive, not independent replications.
    pairs=[]
    for name,(before,after) in CONTRASTS.items():
        merge_keys=['model',*KEY,'label_seed']
        p=matched[matched.feature_set.eq(before)].merge(matched[matched.feature_set.eq(after)],on=merge_keys,suffixes=('_before','_after'),validate='one_to_one')
        p['brier_gain']=p.brier_before-p.brier_after;p['contrast']=name;pairs.append(p[merge_keys+['contrast','brier_gain']])
    paired=pd.concat(pairs,ignore_index=True);paired.to_csv(out/'paired_gains.csv',index=False)
    paired.groupby(['model','cohort_seed','contrast']).brier_gain.mean().reset_index().to_csv(out/'gains_by_cohort.csv',index=False)
    paired.groupby(['model','alpha','contrast']).brier_gain.mean().reset_index().to_csv(out/'gains_by_alpha.csv',index=False)
    analysis=dict(common_conditions=len(fixed),common_condition_keys=[list(v) for v in sorted(fixed)],models=models,seeds=seeds,bootstrap_repetitions=10000,bootstrap_seed=20261019,scope='Conditional split/CV-seed mean CIs on fixed corrected FUGW outputs; not concept-population CIs; unadjusted multiple comparisons.')
    (out/'analysis_design.json').write_text(json.dumps(analysis,indent=2)+'\n')
    # Candidate prevalence and constant baseline use the identical primary subset.
    constants=data[data.feature_set.eq('constant_prevalence')]
    constants=constants[[tuple(v) in fixed for v in constants[KEY].to_numpy()]]
    baseline=constants.groupby('model')[['brier','log_loss']].mean()
    baseline.to_csv(out/'matched_constant_baseline.csv')
    subsetdiag=diag[[tuple(v) in fixed for v in diag[KEY].to_numpy()]]
    subsetdiag.groupby('model').candidate_positive_rate.mean().to_csv(out/'matched_prevalence.csv')
    def fmt(row):return f'{row["mean"]:.5f} [{row.ci_low:.5f}, {row.ci_high:.5f}]'
    lines=['# NaN修正後のシミュレーション結果と95%信頼区間','',f'6埋め込みモデル、MeSH概念集合3つ（各240概念）、各27文章条件×4alpha=108条件/モデル、計{len(diag)} FUGW条件を再計算。正解は共有概念IDで定義、source/targetの概念集合は100%共通。特徴量は列正規化後に平均行ノルム二乗を1に補正。rho=1、epsilon=0.001。旧結果は混合していない。','',f'学習96件・評価96件、分割と内部CVを20seed（1000–1019）で反復。LRは標準化、class_weight=balanced、C=[0.01,0.1,1,10]、少数クラス数に応じ最大3-fold CV、選択指標log loss。予測平均を学習正例率に揃える補正を適用。少数クラス不足はskipし、再抽選しない。','',f'主比較は全6モデル・全20seedで回帰が成立する共通{len(fixed)}条件に固定し、条件を等重み平均。集合別条件数: {dict(pd.Series([v[0] for v in fixed]).value_counts().sort_index())}。完全またはほぼ完全な対応など学習不能条件が除かれる選択偏りがあり、全設計の平均ではない。モデル別全成功条件の平均はmodel_specific_feature_means.csvに別保存。','', '95% CIはseed単位の対応付きpercentile bootstrap（10,000回）。全モデル・特徴量・条件で同じseedを再抽出する。固定済み概念集合・候補での分割/CV乱数に関する平均の区間であり、概念母集団、置換文章、FUGW数値不安定性に対する一般化区間ではない。3つの概念集合はbootstrap単位にしていない。多重比較補正なし。split_p025/p975は個々の分割の変動範囲であり、平均のCIとは異なる。','', '## 平均Brier [95% CI]','', '|モデル|π|π+C|π+M|π+C+M|','|---|---|---|---|---|']
    for model in models:
        g=intervals[intervals.model.eq(model)&intervals.metric.eq('brier')].set_index('quantity')
        lines.append('|'+model+'|'+'|'.join(fmt(g.loc[f]) for f in FEATURES)+'|')
    lines+=['','## C/M追加によるBrier改善 [95% CI]','','正は改善、負は悪化。差の対応付きCIで評価する。','','|モデル|C追加: π→π+C|M追加: π→π+M|C追加: π+M→全部|M追加: π+C→全部|','|---|---|---|---|---|']
    for model in models:
        g=intervals[intervals.model.eq(model)&intervals.metric.eq('brier')].set_index('quantity');lines.append('|'+model+'|'+'|'.join(fmt(g.loc[c]) for c in CONTRASTS)+'|')
    lines+=['','## 候補正例率とベースライン','','|モデル|共通条件の候補正例率|定数正例率予測のBrier|','|---|---:|---:|']
    for model in models:lines.append(f'|{model}|{subsetdiag[subsetdiag.model.eq(model)].candidate_positive_rate.mean():.4f}|{baseline.loc[model,"brier"]:.5f}|')
    lines+=['','正例率がモデルで異なるため、絶対Brierの大小を埋め込み能力の順位と解釈しない。主たる問いは各モデル内の対応付き追加効果。ROC-AUC/AP/log lossの区間、alpha/概念集合別の効果、学習失敗のカバレッジをCSVに保存した。','', '## πへの追加効果の解釈','']
    for model in models:
        g=intervals[intervals.model.eq(model)&intervals.metric.eq('brier')].set_index('quantity')
        conclusions=[]
        for label,name in [('C','C_given_pi'),('M','M_given_pi')]:
            r=g.loc[name];conclusions.append(label+('は改善（CI全体が正）' if r.ci_low>0 else 'は悪化（CI全体が負）' if r.ci_high<0 else 'の方向は明確でない（CIが0を含む）'))
        lines.append('- '+model+': '+'、'.join(conclusions)+'。')
    (out/'summary_ja.md').write_text('\n'.join(lines)+'\n')
    # Standalone table suitable for later manuscript inclusion.
    tex=['% Corrected simulation; conditional split-seed CIs. See summary_ja.md for coverage and caveats.','\\begin{tabular}{lrrrr}','\\hline','Model & $\\pi$ & $\\pi+C$ & $\\pi+M$ & $\\pi+C+M$ \\\\','\\hline']
    for model in models:
        g=intervals[intervals.model.eq(model)&intervals.metric.eq('brier')].set_index('quantity');tex.append(model+' & '+' & '.join(fmt(g.loc[f]) for f in FEATURES)+' \\\\')
    tex+=['\\hline','\\end{tabular}'];(out/'brier_ci_table.tex').write_text('\n'.join(tex)+'\n')
    print('\n'.join(lines),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=16);p.add_argument('--summarize-only',action='store_true');args=p.parse_args()
    out=BASE/'results_corrected_confidence_intervals';out.mkdir(exist_ok=True)
    models=[m for m in json.loads((BASE/'config/models.json').read_text()) if (BASE/'embeddings'/m/'embeddings.npz').exists()]
    seeds=list(range(1000,1020));conditions=pd.read_csv(BASE/'design/conditions.csv').to_dict('records')
    config=dict(models=models,seeds=seeds,feature_sets=FEATURES,feature_normalization='column_unit_energy',script_sha256=sha(__file__),fugw_script_sha256=sha(BASE/'run_simulation.py'),evaluator_sha256=sha(BASE.parent/'mesh/compare_feature_combinations.py'),conditions_sha256=sha(BASE/'design/conditions.csv'),embedding_sha256={m:sha(BASE/'embeddings'/m/'embeddings.npz') for m in models},rho=1,epsilon=.001,nits_bcd=10,nits_uot=1000,tol_uot=1e-6,tol_bcd=1e-8,tol_loss=1e-8,train_frac=.4,eval_frac=.4,cs=[.01,.1,1,10],cv_folds=3)
    path=out/'config.json'
    if path.exists() and json.loads(path.read_text())!=config:raise ValueError('Config/code/input changed; use a fresh result directory')
    path.write_text(json.dumps(config,indent=2)+'\n')
    tasks=[(m,c,a,seeds,str(out)) for m in models for c in conditions for a in [0,.1,.5,.9]]
    rows=[]
    if not args.summarize_only:
        (out/'completion.json').write_text(json.dumps(dict(status='running',total=len(tasks)))+'\n')
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(run,t) for t in tasks]
            for future in as_completed(futures):
                rows.append(future.result())
                (out/'progress.json').write_text(json.dumps(dict(finished=len(rows),total=len(tasks),failed=sum(r['status']!='completed' for r in rows)))+'\n')
                if len(rows)%12==0:print(f'Completed {len(rows)}/{len(tasks)}; failures {sum(r["status"]!="completed" for r in rows)}',flush=True)
        failures=[r for r in rows if r['status']!='completed']
        if failures:
            (out/'completion.json').write_text(json.dumps(dict(status='failed',failures=failures),indent=2)+'\n');raise SystemExit(1)
    if len(list((out/'runs').rglob('checkpoint.json')))!=len(tasks):raise ValueError('Incomplete condition set')
    summarize(out,models,seeds)
    (out/'completion.json').write_text(json.dumps(dict(status='completed',models=models,fugw_conditions=len(tasks),seeds=seeds),indent=2)+'\n')
if __name__=='__main__':main()
