#!/usr/bin/env python3
"""Paired Nomic ST2 prefix experiment using pinned local weights and original seeds."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import argparse,json,subprocess,sys,time,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
ROOT=BASE/'prefix_experiments'
VARIANTS={'clustering':('st2_clustering','st2_clustering'),'query_document':('st2_query','st2_document')}
FEATURES=['pi','pi+C','pi+M','pi+C+M'];KEY=['cohort_seed','condition','alpha']
CONTRASTS={'C_given_pi':('pi','pi+C'),'M_given_pi':('pi','pi+M'),'C_given_piM':('pi+M','pi+C+M'),'M_given_piC':('pi+C','pi+C+M')}
SEEDS=list(range(1000,1020))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def prepare():
    ROOT.mkdir(exist_ok=True)
    original=json.loads((BASE/'embeddings/modernbertST2/metadata.json').read_text())
    registry={name:dict(backend='sentence_transformer',model_id=original['config']['model_id'],revision=original['resolved_revision'],input_prefix=prefix) for name,prefix in [('st2_clustering','clustering: '),('st2_query','search_query: '),('st2_document','search_document: ')]}
    (ROOT/'registry.json').write_text(json.dumps(registry,indent=2)+'\n')
    config=dict(model_id=original['config']['model_id'],revision=original['resolved_revision'],prefix_variants=VARIANTS,seeds=SEEDS,feature_sets=FEATURES,source_design_sha256=sha(BASE/'design/conditions.csv'),fugw_script_sha256=sha(BASE/'run_simulation.py'),evaluator_sha256=sha(BASE.parent/'mesh/compare_feature_combinations.py'),script_sha256=sha(__file__),baseline_config_sha256=sha(BASE/'results_corrected_confidence_intervals/config.json'),feature_normalization='column_unit_energy',rho=1,epsilon=.001,nits_bcd=10,nits_uot=1000,tol_uot=1e-6,tol_bcd=1e-8,tol_loss=1e-8,train_frac=.4,eval_frac=.4,cs=[.01,.1,1,10],cv_folds=3)
    config=json.loads(json.dumps(config))
    path=ROOT/'config.json'
    if path.exists() and json.loads(path.read_text())!=config:raise ValueError('Protocol/code changed: choose a fresh experiment directory')
    path.write_text(json.dumps(config,indent=2)+'\n')
    # Query-side inventory only needs source texts (720 unique preferred names).
    texts=pd.read_csv(BASE/'design/texts.tsv',sep='\t',keep_default_na=False)
    sources=set()
    for path in pd.read_csv(BASE/'design/conditions.csv').source.unique():sources.update(pd.read_csv(path,sep='\t',keep_default_na=False).text)
    query=ROOT/'query_design';query.mkdir(exist_ok=True);texts[texts.text.isin(sources)].to_csv(query/'texts.tsv',sep='\t',index=False)
    return registry

def embed(workers):
    registry=prepare();commands=[]
    for alias in registry:
        design=ROOT/'query_design' if alias=='st2_query' else BASE/'design'
        commands.append((alias,[sys.executable,str(BASE/'embed_conditions.py'),'--models',alias,'--registry',str(ROOT/'registry.json'),'--design-dir',str(design),'--output-dir',str(ROOT/'embeddings'),'--local-files-only','--batch-size','16','--num-threads','4']))
    processes=[]
    # Each process owns a separate cache and checkpoint. No model/API download.
    for alias,command in commands:
        log=(ROOT/f'embed_{alias}.log').open('w');processes.append((alias,subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT),log))
    failures=[]
    for alias,process,log in processes:
        code=process.wait();log.close();print('Embedding ended',alias,code,flush=True)
        if code:failures.append(alias)
    if failures:raise RuntimeError('Embedding failed: '+str(failures))

def run(task):
    variant,record,alpha=task
    import run_simulation as sim
    sim.COMBINATIONS=FEATURES
    folder=ROOT/'runs'/variant/f'cohort{record["cohort_seed"]}'/record['condition']/f'alpha{alpha:g}'
    folder.mkdir(parents=True,exist_ok=True);checkpoint=folder/'checkpoint.json'
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_text())
        if all(sha(folder/name)==digest for name,digest in saved['files'].items()):return dict(status='completed',variant=variant)
    context=dict(model=variant,cohort_seed=record['cohort_seed'],condition=record['condition'],alpha=alpha)
    start=time.monotonic()
    try:
        lookups=[]
        for alias in VARIANTS[variant]:
            p=ROOT/'embeddings'/alias/'embeddings.npz';v=np.load(p,allow_pickle=False);lookups.append(dict(zip(v['text_keys'],v['vectors'])))
        for side in ['source','target']:
            if sha(record[side])!=record[side+'_sha256']:raise ValueError('Changed text input')
        source=pd.read_csv(record['source'],sep='\t',keep_default_na=False);target=pd.read_csv(record['target'],sep='\t',keep_default_na=False)
        xs=np.stack([lookups[0][sim.text_key(t)] for t in source.text]);yt=np.stack([lookups[1][sim.text_key(t)] for t in target.text])
        candidates,info=sim.fugw_candidates(xs,yt,source.concept_ui.to_numpy(),target.concept_ui.to_numpy(),alpha,1,.001,10,1000,1e-6,1e-8,1e-8)
        if not np.isfinite(candidates[['pi_score','c_source','m_source']]).all().all():raise ValueError('Nonfinite candidate features')
        metrics,_,fits=sim.evaluate(candidates,SEEDS,.4,.4,[.01,.1,1,10],3,{**context,**{k:v for k,v in info.items() if k in ['candidate_positive_rate','geometry_spearman','loss_total']}})
        candidates.to_csv(folder/'candidates.csv',index=False);metrics.to_csv(folder/'metrics.csv',index=False);fits.to_csv(folder/'fits.csv',index=False)
        info.update(**context,elapsed_seconds=time.monotonic()-start)
        (folder/'diagnostics.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        checkpoint.write_text(json.dumps(dict(files={name:sha(folder/name) for name in ['candidates.csv','metrics.csv','fits.csv','diagnostics.json']}),indent=2)+'\n')
        return dict(status='completed',variant=variant)
    except Exception as e:
        failure=dict(status='failed',error=repr(e),**context);(folder/'failure.json').write_text(json.dumps(failure,indent=2)+'\n');return failure

def evaluate(workers):
    prepare()
    hashes={alias:sha(ROOT/'embeddings'/alias/'embeddings.npz') for pair in VARIANTS.values() for alias in pair}
    path=ROOT/'embedding_hashes.json'
    if path.exists() and json.loads(path.read_text())!=hashes:raise ValueError('Embedding exports changed')
    path.write_text(json.dumps(hashes,indent=2)+'\n')
    tasks=[(v,r,a) for v in VARIANTS for r in pd.read_csv(BASE/'design/conditions.csv').to_dict('records') for a in [0,.1,.5,.9]]
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run,t) for t in tasks]
        for f in as_completed(futures):
            results.append(f.result());status=dict(status='running',finished=len(results),total=len(tasks),failed=sum(r['status']!='completed' for r in results))
            (ROOT/'progress.json').write_text(json.dumps(status)+'\n')
            if len(results)%12==0:print(status,flush=True)
    failures=[r for r in results if r['status']!='completed']
    if failures:
        (ROOT/'completion.json').write_text(json.dumps(dict(status='failed',failures=failures),indent=2)+'\n');raise RuntimeError(str(failures))
    summarize()

def summarize():
    metrics=[];diagnostics=[]
    roots=[('no_prefix',BASE/'results_corrected_confidence_intervals/runs/modernbertST2')]+[(v,ROOT/'runs'/v) for v in VARIANTS]
    for name,root in roots:
        checkpoints=list(root.rglob('checkpoint.json'))
        if len(checkpoints)!=108:raise ValueError(f'{name}: incomplete {len(checkpoints)}/108')
        for checkpoint in checkpoints:
            saved=json.loads(checkpoint.read_text())
            for file,digest in saved['files'].items():
                if sha(checkpoint.parent/file)!=digest:raise ValueError('Changed artifact')
            m=pd.read_csv(checkpoint.parent/'metrics.csv');m['model']=name;metrics.append(m)
            d=json.loads((checkpoint.parent/'diagnostics.json').read_text());d['model']=name;diagnostics.append(d)
    m=pd.concat(metrics,ignore_index=True);d=pd.DataFrame(diagnostics);m.to_csv(ROOT/'metrics.csv',index=False);d.to_csv(ROOT/'fugw_diagnostics.csv',index=False)
    valid=m[m.stage.eq('calibrated')&m.status.eq('completed')]
    counts=valid[valid.feature_set.eq('pi')].groupby(KEY).size();common=set(counts[counts.eq(3*len(SEEDS))].index)
    if not common:raise ValueError('No common learnable conditions')
    rng=np.random.default_rng(20261019);draws=rng.integers(0,len(SEEDS),(10000,len(SEEDS)))
    def ci(v):
        v=np.asarray(v);lo,hi=np.quantile(v[draws].mean(1),[.025,.975]);return dict(mean=float(v.mean()),ci_low=float(lo),ci_high=float(hi))
    names=[v for v,_ in roots];outrows=[]
    def analyze(keys,scope):
        data=valid[[tuple(v) in keys for v in valid[KEY].to_numpy()]]
        means=data.groupby(['model','label_seed','feature_set'])[['brier','log_loss','roc_auc','ap']].mean().reset_index()
        for (model,feature),g in means.groupby(['model','feature_set']):
            for metric in ['brier','log_loss','roc_auc','ap']:outrows.append(dict(scope=scope,model=model,quantity=feature,metric=metric,conditions=len(keys),**ci(g.sort_values('label_seed')[metric])))
        for model,g in means.groupby('model'):
            for contrast,(before,after) in CONTRASTS.items():
                for metric in ['brier','log_loss']:
                    p=g.pivot(index='label_seed',columns='feature_set',values=metric).sort_index();outrows.append(dict(scope=scope,model=model,quantity=contrast,metric=metric,conditions=len(keys),**ci(p[before]-p[after])))
        for name in names[1:]:
            for feature in FEATURES:
                p=means[means.feature_set.eq(feature)].pivot(index='label_seed',columns='model',values='brier').sort_index()
                outrows.append(dict(scope=scope,model=name,quantity='prefix_vs_baseline:'+feature,metric='brier',conditions=len(keys),**ci(p.no_prefix-p[name])))
        data.to_csv(ROOT/f'{scope}_matched_metrics.csv',index=False)
        return means
    analyze(common,'all_common')
    old=pd.read_csv(BASE/'results_corrected_confidence_intervals/matched_metrics.csv');oldkeys=set(map(tuple,old[KEY].drop_duplicates().to_numpy()));legacycommon=common&oldkeys
    if legacycommon:analyze(legacycommon,'previous44_intersection')
    intervals=pd.DataFrame(outrows);intervals.to_csv(ROOT/'intervals.csv',index=False)
    # Mapping correctness uses all 108 conditions, including perfect mappings.
    accuracy=d.groupby('model').candidate_positive_rate.mean().reindex(names)
    d.groupby(['model','cohort_seed']).candidate_positive_rate.mean().to_csv(ROOT/'mapping_accuracy_by_cohort.csv')
    d.groupby(['model','alpha']).candidate_positive_rate.mean().to_csv(ROOT/'mapping_accuracy_by_alpha.csv')
    d['kind']=d.condition.str.rsplit('_',n=1).str[0];d.groupby(['model','kind']).candidate_positive_rate.mean().to_csv(ROOT/'mapping_accuracy_by_kind.csv')
    # LR feature effects stratified by alpha and text type on the common set.
    data=valid[[tuple(v) in common for v in valid[KEY].to_numpy()]].copy();data['kind']=data.condition.str.rsplit('_',n=1).str[0]
    subgroup_rows=[]
    for by in ['alpha','kind']:
        for (model,level),g in data.groupby(['model',by]):
            for contrast,(before,after) in CONTRASTS.items():
                p=g.groupby(['label_seed','feature_set']).brier.mean().unstack().reindex(SEEDS)
                subgroup_rows.append(dict(group=by,model=model,level=level,contrast=contrast,conditions=len(g[KEY].drop_duplicates()),**ci(p[before]-p[after])))
    pd.DataFrame(subgroup_rows).to_csv(ROOT/'subgroup_feature_gains.csv',index=False)
    coverage=[]
    for name in names:
        g=valid[valid.model.eq(name)&valid.feature_set.eq('pi')];c=g.groupby(KEY).size()
        coverage.append(dict(variant=name,fugw_conditions=108,all_seed_learnable_conditions=int(c.eq(len(SEEDS)).sum()),learnable_condition_seed_groups=len(g),mapping_accuracy=accuracy[name]))
    pd.DataFrame(coverage).to_csv(ROOT/'coverage.csv',index=False)
    def fmt(r):return f'{r["mean"]:.5f} [{r.ci_low:.5f}, {r.ci_high:.5f}]'
    lines=['# ModernBERT ST2: prefix比較','', '同じnomic-ai/modernbert-embed-base snapshotと768次元、mean pooling、最大512tokens、L2正規化で比較。no_prefixは既存修正後の計算をハッシュ照合して再利用。clusteringは両側clustering: 、query_documentはsourceにsearch_query: 、targetにsearch_document: を付与。prefix以外の推論・FUGW・回帰設定と20seed（1000–1019）は固定。prefixは学習せず、正解ラベルに基づく選択もしていない。','', '## 対応そのものの正解率（全108条件の平均）','', '|入力設定|候補正解率|全20seedで回帰可能な条件数|','|---|---:|---:|']
    for r in coverage:lines.append(f'|{r["variant"]}|{r["mapping_accuracy"]:.5f}|{r["all_seed_learnable_conditions"]}|')
    lines+=['','候補正解率は240候補/条件を既知概念IDで採点。分割seedによって変化しないため、分割CIは付けない。全108条件には同一文章・完全対応条件も含む。','',f'## 共通{len(common)}条件でのBrier [95% CI]','', '|入力設定|pi|pi+C|pi+M|pi+C+M|','|---|---|---|---|---|']
    main=intervals[intervals.scope.eq('all_common')&intervals.metric.eq('brier')]
    for name in names:
        g=main[main.model.eq(name)].set_index('quantity');lines.append('|'+name+'|'+'|'.join(fmt(g.loc[f]) for f in FEATURES)+'|')
    lines+=['','## 特徴量追加によるBrier改善 [95% CI]','','|入力設定|C追加: pi→pi+C|M追加: pi→pi+M|C追加: pi+M→全部|M追加: pi+C→全部|','|---|---|---|---|---|']
    for name in names:
        g=main[main.model.eq(name)].set_index('quantity');lines.append('|'+name+'|'+'|'.join(fmt(g.loc[c]) for c in CONTRASTS)+'|')
    lines+=['',f'旧6モデル共通44条件との交差は{len(legacycommon)}条件。previous44_intersection_*とintervals.csvの同scopeに別保存。','', '区間は固定済み候補に条件付けた分割/CV seed平均の対応付きpercentile bootstrap（10,000回、乱数20261019）。概念母集団やprefix選択に対する一般化CIではない。多重比較補正なし。共通条件への限定は学習不能条件の除外という選択偏りを伴う。prefix間では誤対応と正例率も変化するため、Brier差を同じラベルに対する純粋な分類器改善と解釈しない。対応率と各variant内のC/M効果を合わせて評価する。query/documentでは同じ文章でもprefixが異なり、identity対照は同一ベクトル対照にならない。','', 'prefixはNomicの公式入力規約に基づく。clusteringは同一概念の対称比較、query/documentは検索という異なる利用解釈であり、どちらがこの課題で最適かは事前には決まらない。']
    (ROOT/'summary_ja.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
    (ROOT/'analysis_design.json').write_text(json.dumps(dict(common_conditions=[list(v) for v in sorted(common)],previous44_intersection=[list(v) for v in sorted(legacycommon)],bootstrap_repetitions=10000,bootstrap_seed=20261019),indent=2)+'\n')
    (ROOT/'completion.json').write_text(json.dumps(dict(status='completed',new_fugw_conditions=216,baseline_conditions=108,seeds=SEEDS),indent=2)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','embed','evaluate','report'],default='all');p.add_argument('--workers',type=int,default=48);args=p.parse_args()
    if args.stage in ['all','embed']:embed(args.workers)
    if args.stage in ['all','evaluate']:evaluate(args.workers)
    if args.stage=='report':summarize()
if __name__=='__main__':main()
