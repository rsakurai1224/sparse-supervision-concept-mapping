#!/usr/bin/env python3
"""Describe model-specific effects, including subgroup split-seed intervals."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent/'results_corrected_confidence_intervals'
FEATURES=['pi','pi+C','pi+M','pi+C+M']
CONTRASTS={'C_given_pi':('pi','pi+C'),'M_given_pi':('pi','pi+M'),'C_given_piM':('pi+M','pi+C+M'),'M_given_piC':('pi+C','pi+C+M')}
KEY=['cohort_seed','condition','alpha']
def main():
    out=BASE/'model_trends';out.mkdir(exist_ok=True)
    m=pd.read_csv(BASE/'matched_metrics.csv');intervals=pd.read_csv(BASE/'intervals.csv');allmetrics=pd.read_csv(BASE/'metrics.csv')
    models=list(m.model.unique());seeds=sorted(m.label_seed.unique());rng=np.random.default_rng(20261019);draws=rng.integers(0,len(seeds),(10000,len(seeds)))
    m['kind']=m.condition.str.rsplit('_',n=1).str[0];m['fraction']=m.condition.str.rsplit('_',n=1).str[1].astype(float)
    def ci(x):
        x=np.asarray(x);lo,hi=np.quantile(x[draws].mean(1),[.025,.975]);return dict(mean=x.mean(),ci_low=lo,ci_high=hi)
    pairs=[]
    keys=['model',*KEY,'label_seed','kind','fraction']
    for name,(before,after) in CONTRASTS.items():
        p=m[m.feature_set.eq(before)].merge(m[m.feature_set.eq(after)],on=keys,suffixes=('_before','_after'),validate='one_to_one')
        p['contrast']=name
        for metric in ['brier','log_loss','roc_auc','ap']:
            p[metric+'_gain']=(p[metric+'_before']-p[metric+'_after']) if metric in ['brier','log_loss'] else (p[metric+'_after']-p[metric+'_before'])
        pairs.append(p[keys+['contrast']+[x+'_gain' for x in ['brier','log_loss','roc_auc','ap']]])
    pairs=pd.concat(pairs,ignore_index=True)
    tables={}
    for subgroup in [['alpha'],['kind'],['kind','fraction'],['cohort_seed']]:
        columns=['model','contrast',*subgroup];rows=[]
        for key,g in pairs.groupby(columns):
            seed=g.groupby('label_seed')[[x+'_gain' for x in ['brier','log_loss','roc_auc','ap']]].mean().reindex(seeds)
            for metric in ['brier','log_loss','roc_auc','ap']:
                rows.append(dict(zip(columns,key),metric=metric,conditions=len(g[KEY].drop_duplicates()),**ci(seed[metric+'_gain'])))
        table=pd.DataFrame(rows);name='_'.join(subgroup);table.to_csv(out/f'paired_intervals_by_{name}.csv',index=False);tables[name]=table
    # Overall ranking effects also need paired intervals, not marginal CI overlap.
    overall=[]
    for (model,contrast),g in pairs.groupby(['model','contrast']):
        for metric in ['brier','log_loss','roc_auc','ap']:
            v=g.groupby('label_seed')[metric+'_gain'].mean().reindex(seeds)
            overall.append(dict(model=model,contrast=contrast,metric=metric,**ci(v)))
    pd.DataFrame(overall).to_csv(out/'paired_intervals_all_metrics.csv',index=False)
    fixed=set(map(tuple,m[KEY].drop_duplicates().to_numpy()));raw=allmetrics[allmetrics.feature_set.eq('raw_pi')]
    raw=raw[[tuple(v) in fixed for v in raw[KEY].to_numpy()]]
    raw.groupby('model')[['roc_auc','ap']].mean().to_csv(out/'raw_pi_ranking_means.csv')
    def fmt(r):return f'{r["mean"]:+.5f} [{r.ci_low:+.5f}, {r.ci_high:+.5f}]'
    lines=['# モデル別・条件別の全傾向','', 'NaN修正後の6モデル・648 FUGW条件・20分割/CV seedの結果。主比較は全モデル・全seedで学習が成立する44条件（cohort101:20、102:20、103:4）に固定。以下のCIは固定したデータに条件付けたseed平均の対応付きbootstrap区間（10,000回）、多重比較補正なし。正のgainは全指標で改善を表す。モデル差と条件依存性は分析対象であり、同じ方向の効果を要求しない。','', '## 全特徴量セットの指標平均','', '|モデル|特徴量|Brier|log loss|ROC-AUC|AP|','|---|---|---:|---:|---:|---:|']
    means=m.groupby(['model','feature_set'])[['brier','log_loss','roc_auc','ap']].mean()
    for model in models:
        for f in FEATURES:
            r=means.loc[(model,f)];lines.append(f'|{model}|{f}|{r.brier:.5f}|{r.log_loss:.5f}|{r.roc_auc:.5f}|{r.ap:.5f}|')
    lines+=['','全特徴量・全指標の個別CIは親ディレクトリのintervals.csv、対応付き効果のCIはpaired_intervals_all_metrics.csvを参照。','', '## alpha別のC/M追加効果と95% CI','', '各alphaの共通条件数は11。alpha=0ではCを仕様上0とするためCの効果は0になる。alpha=0.9は構造項への重みが大きい。','', '|モデル|alpha|C追加（pi→pi+C）|M追加（pi→pi+M）|C追加（pi+M→全部）|','|---|---:|---|---|---|']
    t=tables['alpha'];t=t[t.metric.eq('brier')]
    for model in models:
        for a in [0,.1,.5,.9]:
            g=t[t.model.eq(model)&t.alpha.eq(a)].set_index('contrast');lines.append(f'|{model}|{a:g}|'+ '|'.join(fmt(g.loc[c]) for c in ['C_given_pi','M_given_pi','C_given_piM'])+'|')
    for name,title in [('kind','文章種類別'),('kind_fraction','文章種類・置換割合別'),('cohort_seed','概念集合別')]:
        t=tables[name];t=t[t.metric.eq('brier')];group_columns=[v for v in name.split('_') if v] if name!='cohort_seed' else ['cohort_seed']
        lines+=['',f'## {title}のBrier改善と95% CI','', '|モデル|条件|共通条件数|C追加（pi→pi+C）|M追加（pi→pi+M）|C追加（pi+M→全部）|','|---|---|---:|---|---|---|']
        for key,g in t.groupby(['model',*group_columns]):
            h=g.set_index('contrast');lines.append('|'+str(key[0])+'|'+'/'.join(map(str,key[1:]))+'|'+str(int(g.conditions.iloc[0]))+'|'+'|'.join(fmt(h.loc[c]) for c in ['C_given_pi','M_given_pi','C_given_piM'])+'|')
    lines+=['','## 読み取り上の範囲','', '- alpha別では同じ11文章・概念集合条件を比較する。文章種類・置換割合・集合別の条件構成は異なるため、これらの差を純粋な置換率効果や集合効果と断定しない。44条件の主比較に同一文章条件や25%置換条件は含まれない。','- モデルごとに全20seedで学習可能な条件を使う副次集計は親ディレクトリmodel_specific_feature_means.csvを参照。対象条件数はモデルで異なるため、主比較との違いは集計対象依存性として記述する。','- Brier/log lossは確率の正確さ、ROC-AUC/APは順位性能を評価する。Brier改善が順位性能の改善を必ず伴うとは限らない。','- この分析ではCのみ、Mのみ、C+M、非線形分類器は再学習していない。「全傾向」は今回計算した4特徴量セット・6モデル・設計条件に関するもの。','- 各モデルの絶対指標差には候補正例率の差も含まれる。モデルの医学知識や構造類似性が効果差の原因だとは、この比較だけでは特定できない。']
    (out/'summary_ja.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True)
    for ax,model in zip(axes.flat,models):
        for contrast,label,color,offset in [('C_given_pi','Add C to pi','#b56836',-.012),('M_given_pi','Add M to pi','#167f84',.012)]:
            g=tables['alpha'];g=g[g.model.eq(model)&g.metric.eq('brier')&g.contrast.eq(contrast)].sort_values('alpha')
            ax.errorbar(g.alpha+offset,g['mean'],yerr=[g['mean']-g.ci_low,g.ci_high-g['mean']],marker='o',capsize=3,label=label,color=color)
        ax.axhline(0,color='gray',lw=.8);ax.set_title(model);ax.set_xticks([0,.1,.5,.9]);ax.set_xlabel('FUGW alpha');ax.set_ylabel('Paired Brier reduction');ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=8);fig.suptitle('Model-dependent feature effects across alpha (95% conditional seed CIs)');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'effects_by_alpha.{ext}',dpi=220)
    plt.close(fig)
    print(tables['kind'][tables['kind'].metric.eq('brier')].to_string(index=False))
if __name__=='__main__':main()
