#!/usr/bin/env python3
"""Paired training-seed CIs after complete reference labeling in the prefix study."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
VARIANTS=['no_prefix','clustering','query_document']
CONTRASTS={'C_given_pi':('pi','pi+C'),'M_given_pi':('pi','pi+M'),'C_given_piM':('pi+M','pi+C+M'),'M_given_piC':('pi+C','pi+C+M')}
def summarize(root):
    path=root/'evaluation/evaluation_summary.csv'
    if not path.exists():
        print('Probability CI report pending: complete LLM references and evaluate first.');return
    config=json.loads((root/'config.json').read_text());original=json.loads((Path(__file__).resolve().parent/'mesh_style_analysis/config.json').read_text())
    seeds=sorted(config['seeds']);comparison=original['comparison_frac'];frame=pd.read_csv(path,low_memory=False)
    valid=frame[frame.status.eq('completed')&frame.stage.eq('calibrated')].copy()
    out=root/'report';out.mkdir(exist_ok=True);rng=np.random.default_rng(20261020);draws=rng.integers(0,len(seeds),(10000,len(seeds)))
    def ci(x):
        x=np.asarray(x);lo,hi=np.quantile(x[draws].mean(1),[.025,.975]);return dict(mean=x.mean(),ci_low=lo,ci_high=hi,n_seeds=len(x))
    rows=[];coverage=[];paired=[]
    for (fraction,learner),group in valid.groupby(['sample_frac','learner']):
        features=sorted(group.feature_set.unique())
        count=group.groupby('pattern').size();expected=len(VARIANTS)*len(seeds)*len(features)
        patterns=set(count[count.eq(expected)].index);coverage.append(dict(sample_frac=fraction,learner=learner,features=features,common_patterns=sorted(patterns)))
        group=group[group.pattern.isin(patterns)]
        if group.empty:continue
        means=group.groupby(['embedding','seed','feature_set'])[['brier','log_loss','roc_auc','ap']].mean().reset_index()
        for (variant,feature),g in means.groupby(['embedding','feature_set']):
            for metric in ['brier','log_loss','roc_auc','ap']:rows.append(dict(sample_frac=fraction,learner=learner,variant=variant,quantity=feature,metric=metric,patterns=len(patterns),**ci(g.sort_values('seed')[metric])))
        if learner=='logistic' and fraction==comparison:
            for variant,g in means.groupby('embedding'):
                for contrast,(before,after) in CONTRASTS.items():
                    p=g.pivot(index='seed',columns='feature_set',values='brier').sort_index()
                    if before not in p or after not in p:continue
                    rows.append(dict(sample_frac=fraction,learner=learner,variant=variant,quantity=contrast,metric='brier',patterns=len(patterns),**ci(p[before]-p[after])))
            for (variant,pattern,alpha),g in group.groupby(['embedding','pattern','alpha']):
                p=g.pivot(index='seed',columns='feature_set',values='brier').sort_index()
                for contrast,(before,after) in CONTRASTS.items():
                    if before in p and after in p:paired.append(dict(variant=variant,pattern=pattern,alpha=alpha,contrast=contrast,**ci(p[before]-p[after])))
    table=pd.DataFrame(rows);table.to_csv(out/'intervals.csv',index=False);pd.DataFrame(paired).to_csv(out/'feature_gains_by_parameter.csv',index=False)
    (out/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    # Replace the legacy summarizer's empty historical loss table with actual new losses.
    losses=[]
    for path in (root/'mapping').glob('*/*/diagnostics.json'):
        d=json.loads(path.read_text());losses.append(dict(embedding=d['variant'],pattern=d['pattern'],alpha=d['alpha'],rho=d['rho'],epsilon=d['epsilon'],loss_total=d['losses']['total'],transport_mass=d['transport_mass']))
    pd.DataFrame(losses).to_csv(root/'evaluation/loss_diagnostics_source.csv',index=False)
    lines=['# Informa–GWAS: prefix付き確率評価','', f'元のInforma評価と同じ固定20%評価集合・学習seed{seeds}、学習割合5/10/20/40%、7種類のLR特徴量、pi+C+Mを使うLR/HGB/MLPを比較。CIは固定済み評価・参照ラベルでの学習seed平均を対応付きpercentile bootstrap（10,000回、乱数20261020）したもの。seed数が少なく、母集団への一般化区間ではない。元評価と同様、ラベルyesを正例、related/noを負例とする。','', '## 学習割合5%・LRのBrier [95% CI]','', '|入力設定|pi|pi+C|pi+M|pi+C+M|','|---|---|---|---|---|']
    def fmt(row):return f'{row["mean"]:.5f} [{row.ci_low:.5f}, {row.ci_high:.5f}]'
    main=table[table.sample_frac.eq(comparison)&table.learner.eq('logistic')&table.metric.eq('brier')]
    for variant in VARIANTS:
        g=main[main.variant.eq(variant)].set_index('quantity')
        lines.append('|'+variant+'|'+'|'.join(fmt(g.loc[f]) if f in g.index else 'unavailable' for f in ['pi','pi+C','pi+M','pi+C+M'])+'|')
    lines+=['', '各入力設定で候補や正例率も変わるため、prefix間のBrier差を同一ラベル上での純粋な分類器性能差と解釈しない。C/M効果は各設定内の対応付き比較として評価する。全参照判定が揃う前の部分集合比較は行わない。多重比較補正なし。学習割合・非線形比較・alpha別効果はCSVに保存した。']
    (out/'summary_ja.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'st2_prefix_experiment');args=p.parse_args();summarize(args.output_dir.resolve())
if __name__=='__main__':main()
