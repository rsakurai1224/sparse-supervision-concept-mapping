#!/usr/bin/env python3
"""Control text/cohort composition when comparing alpha in the ST2 prefix study."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent/'prefix_experiments'
def main():
    m=pd.read_csv(ROOT/'all_common_matched_metrics.csv')
    keys=m[['cohort_seed','condition','alpha']].drop_duplicates()
    count=keys.groupby(['cohort_seed','condition']).alpha.nunique()
    blocks=set(count[count.eq(4)].index)
    m=m[[tuple(v) in blocks for v in m[['cohort_seed','condition']].to_numpy()]]
    m.to_csv(ROOT/'alpha_balanced_metrics.csv',index=False)
    rng=np.random.default_rng(20261019);draws=rng.integers(0,20,(10000,20))
    def ci(x):
        x=np.asarray(x);lo,hi=np.quantile(x[draws].mean(axis=1),[.025,.975]);return dict(mean=x.mean(),ci_low=lo,ci_high=hi)
    rows=[];contrasts={'C_given_pi':('pi','pi+C'),'M_given_pi':('pi','pi+M'),'C_given_piM':('pi+M','pi+C+M')}
    for (model,alpha),g in m.groupby(['model','alpha']):
        means=g.groupby(['label_seed','feature_set']).brier.mean().unstack().sort_index()
        for feature in means:rows.append(dict(model=model,alpha=alpha,quantity=feature,conditions=len(blocks),**ci(means[feature])))
        for name,(before,after) in contrasts.items():rows.append(dict(model=model,alpha=alpha,quantity=name,conditions=len(blocks),**ci(means[before]-means[after])))
    table=pd.DataFrame(rows);table.to_csv(ROOT/'alpha_balanced_intervals.csv',index=False)
    # Within-seed difference between high and low alpha feature gains.
    paired=[]
    for model,g in m.groupby('model'):
        means=g.groupby(['label_seed','alpha','feature_set']).brier.mean().unstack('feature_set')
        for name,(before,after) in contrasts.items():
            gain=(means[before]-means[after]).unstack('alpha').sort_index()
            paired.append(dict(model=model,contrast=name,comparison='gain(alpha0.9)-gain(alpha0)',**ci(gain[.9]-gain[0.])))
    pd.DataFrame(paired).to_csv(ROOT/'alpha_gain_difference_intervals.csv',index=False)
    lines=['# Prefix実験のalpha依存性','',f'3入力設定・全20seedに共通し、全4alphaで回帰できる同じ{len(blocks)}組の概念集合×文章条件（計{len(blocks)*4}条件）へ限定した。alphaごとの条件構成差を除くための追加集計。正の値はM追加によるBrier改善。CIは固定データに条件付けたseed平均の対応付きbootstrap（10,000回）。','', '|入力設定|alpha=0|alpha=0.1|alpha=0.5|alpha=0.9|','|---|---|---|---|---|']
    for model in ['no_prefix','clustering','query_document']:
        g=table[table.model.eq(model)&table.quantity.eq('M_given_pi')].set_index('alpha')
        lines.append('|'+model+'|'+'|'.join(f'{g.loc[a,"mean"]:.5f} [{g.loc[a,"ci_low"]:.5f}, {g.loc[a,"ci_high"]:.5f}]' for a in [0,.1,.5,.9])+'|')
    lines+=['','alpha_balanced_intervals.csvに各特徴量のBrierとC/M効果、alpha_gain_difference_intervals.csvにalpha=0.9と0の効果差を保存。alphaで推定候補と正解率も変わるため、同一ラベル上の分類器への純粋なalpha効果ではない。rho=1、epsilon=0.001は固定し、これらの感度は今回検証していない。全108条件を使った対応正解率はmapping_accuracy_by_alpha.csvを参照。']
    (ROOT/'alpha_summary_ja.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
