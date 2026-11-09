#!/usr/bin/env python3
"""Summarize paired C/M probability gains; no significance or universal claims."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
KEYS=['model','cohort_seed','condition','kind','changed_fraction','alpha','rho','epsilon','label_seed']
CONTRASTS={'C_given_pi':('pi','pi+C'),'M_given_pi':('pi','pi+M'),
           'C_given_piM':('pi+M','pi+C+M'),'M_given_piC':('pi+C','pi+C+M')}

def summarize(root):
    completion=json.loads((root/'completion.json').read_text())
    if completion['status']!='completed':raise ValueError('Run is not complete')
    d=pd.read_csv(root/'evaluation_summary.csv');out=root/'report';out.mkdir(exist_ok=True)
    if d.duplicated(KEYS+['feature_set','stage']).any():raise ValueError('Duplicate metric rows')
    d[d.status.ne('completed')].to_csv(out/'unavailable.csv',index=False)
    valid=d[(d.status=='completed')&d.stage.eq('calibrated')]
    rows=[]
    for name,(baseline,added) in CONTRASTS.items():
        b=valid[valid.feature_set.eq(baseline)]
        a=valid[valid.feature_set.eq(added)]
        merged=b.merge(a,on=KEYS,suffixes=('_baseline','_added'),validate='one_to_one')
        merged['contrast']=name
        for metric in ['brier','log_loss']:
            merged[f'{metric}_gain']=merged[f'{metric}_baseline']-merged[f'{metric}_added']
        merged['geometry_spearman']=merged.geometry_spearman_baseline
        merged['candidate_positive_rate']=merged.candidate_positive_rate_baseline
        rows.append(merged[KEYS+['contrast','brier_gain','log_loss_gain','geometry_spearman','candidate_positive_rate']])
    pairs=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
    pairs.to_csv(out/'paired_gains_by_label_seed.csv',index=False)
    group=KEYS[:-1]+['contrast']
    if len(pairs):
        cohort=pairs.groupby(group)[['brier_gain','log_loss_gain','geometry_spearman','candidate_positive_rate']].mean().reset_index()
        counts=pairs.groupby(group).size().rename('paired_label_seeds').reset_index()
        cohort=cohort.merge(counts,on=group);cohort.to_csv(out/'paired_gains_by_cohort.csv',index=False)
        cohort.groupby(['model','kind','changed_fraction','alpha','contrast'])[['brier_gain','log_loss_gain','geometry_spearman','candidate_positive_rate']].agg(['mean','std','count']).to_csv(out/'gain_summary.csv')
        for contrast in ['C_given_piM','M_given_piC']:
            models=list(cohort.model.unique());fig,axes=plt.subplots(len(models),2,figsize=(10,max(3,2.4*len(models))),squeeze=False)
            for i,model in enumerate(models):
                for j,kind in enumerate(['synonym','definition']):
                    ax=axes[i,j];f=cohort[(cohort.model==model)&(cohort.kind==kind)&(cohort.contrast==contrast)]
                    for alpha,g in f.groupby('alpha'):
                        avg=g.groupby('changed_fraction').brier_gain.mean()
                        ax.plot(avg.index,avg.values,'o-',label=f'alpha={alpha:g}')
                    ax.axhline(0,color='gray',lw=.7);ax.set_title(f'{model}: {kind}');ax.set(xlabel='Changed target fraction',ylabel='Paired Brier reduction');ax.legend(fontsize=7)
            fig.suptitle(contrast+'; corrected logistic regression; cohort means');fig.tight_layout()
            for suffix in ['png','pdf']:fig.savefig(out/f'{contrast}.{suffix}',dpi=160)
            plt.close(fig)
    metrics=['brier','log_loss','roc_auc','ap']
    probability=d[(d.status=='completed') & d.stage.isin(['calibrated','probability'])]
    by_seed=probability.groupby(KEYS[:-1]+['feature_set'])[metrics].mean().reset_index()
    by_seed.groupby(['model','kind','changed_fraction','alpha','feature_set'])[metrics].mean().to_csv(out/'probability_summary.csv')
    d.groupby(['model','kind','changed_fraction','alpha']).agg(candidate_positive_rate=('candidate_positive_rate','mean'),geometry_spearman=('geometry_spearman','mean')).to_csv(out/'mapping_and_geometry.csv')
    report=['# MeSH由来模擬マッピング：C/Mの追加効果','',f'完了モデル：{", ".join(completion["models"])}。評価行数：{len(d)}。skip行数：{int(d.status.eq("skipped").sum())}。',
            '', '正解概念集合と共有率100%を固定し、target表現のみを変更した。C/Mの追加効果は同じ候補・同じ学習評価行・同じ成功seedで比較し、正のgainを改善と定義する。',
            '', '学習seedを条件内で平均し、概念集合seedを等重みで集計した。概念集合間でIDが重複する可能性があり、独立した生物学的反復ではない。図は記述的平均で、有意性を主張しない。',
            '', 'FUGW再計算によって候補と正例率も変わるため、構造だけの因果効果を分離した実験ではない。C/Mが有用だった場合にも、その原因が埋め込みの誤表現だけであるとは断定できない。',
            '', '同一表現条件は正常性確認用。完全正解など学習ラベルに少数クラスがない場合はモデルをskipし、難しい条件に置換して結果を選別しない。α=0ではCを0にする。',
            '', 'raw_piは確率と扱わず、Brierを計算しない。constant_prevalenceは学習正例率だけを予測する比較対象。確率補正には学習正例率と評価特徴量由来の予測分布を使い、評価正解ラベルは使わない。',
            '', '成果物：gain_summary.csv、paired_gains_by_cohort.csv、probability_summary.csv、mapping_and_geometry.csv、unavailable.csv。']
    (out/'summary_ja.md').write_text('\n'.join(report)+'\n')
    print('Saved report:',out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results-dir',type=Path,default=BASE/'results');a=p.parse_args();summarize(a.results_dir)
if __name__=='__main__':main()
