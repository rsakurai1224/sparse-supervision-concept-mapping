#!/usr/bin/env python3
"""Descriptive paired C-feature ablation by designed MeSH overlap; no refitting."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
OUT=BASE/'feature_ablation/openai/report/c_by_overlap'
def main():
    d=pd.read_csv(BASE/'feature_ablation/openai/seed_averaged_metrics.csv')
    d=d[(d.stage=='calibrated') & d.sample_frac.eq(.05)]
    keys=['input_file','pattern','truepairs']
    assert not d.duplicated(keys+['model']).any()
    b=d.pivot(index=keys,columns='model',values='brier').reset_index()
    l=d.pivot(index=keys,columns='model',values='log_loss').reset_index()
    b['alpha']=b.pattern.str.extract(r'alpha([\d.]+)').astype(float)
    b['overlap']=b.truepairs.str.replace('truepairs','').str.replace('_','.').astype(float)
    raw=pd.read_csv(BASE/'feature_ablation/openai/evaluation_summary.csv')
    prev=raw.groupby('input_file').positive_rate_eval.first()
    b['positive_rate_eval']=b.input_file.map(prev)
    for without,with_c,tag in [('pi','pi+C','pi'),('pi+M','pi+C+M','piM')]:
        b[f'{tag}_brier_gain']=b[without]-b[with_c]
        b[f'{tag}_relative_gain']=b[f'{tag}_brier_gain']/b[without]
        b[f'{tag}_log_loss_gain']=l[without].to_numpy()-l[with_c].to_numpy()
    OUT.mkdir(parents=True,exist_ok=True)
    b.to_csv(OUT/'paired_conditions.csv',index=False)
    rows=[]
    for subset,frame in [('all_alpha',b),('alpha_gt_zero',b[b.alpha>0])]:
        for overlap,g in frame.groupby('overlap'):
            r=dict(subset=subset,overlap=overlap,n_conditions=len(g),positive_rate_eval=g.positive_rate_eval.mean())
            for c in ['pi','pi+C','pi+M','pi+C+M']:r[c]=g[c].mean()
            for tag in ['pi','piM']:
                for metric in ['brier_gain','log_loss_gain']:r[f'{tag}_{metric}']=g[f'{tag}_{metric}'].mean()
                r[f'{tag}_relative_reduction_of_mean']=g[f'{tag}_brier_gain'].mean()/g['pi' if tag=='pi' else 'pi+M'].mean()
                r[f'{tag}_improved_conditions']=int((g[f'{tag}_brier_gain']>1e-12).sum())
                r[f'{tag}_worsened_conditions']=int((g[f'{tag}_brier_gain']<-1e-12).sum())
            rows.append(r)
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False)
    b.groupby(['overlap','alpha'])[['pi_brier_gain','piM_brier_gain']].mean().to_csv(OUT/'by_overlap_alpha.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    g=summary[summary.subset.eq('all_alpha')]
    for c in ['pi','pi+C','pi+M','pi+C+M']:axes[0].plot(g.overlap*100,g[c],marker='o',label=c)
    for tag,label in [('pi','pi → pi+C'),('piM','pi+M → pi+C+M')]:
        axes[1].plot(g.overlap*100,g[f'{tag}_brier_gain'],marker='o',label=label)
    axes[0].set_ylabel('Mean corrected Brier score')
    axes[1].set_ylabel('Paired mean Brier reduction from adding C')
    axes[1].axhline(0,color='gray',lw=.8)
    for ax in axes:ax.set_xlabel('Designed shared-record fraction (%)');ax.legend(fontsize=8)
    fig.suptitle('MeSH / OpenAI: C-feature contribution at 5% labelling')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/f'c_contribution_by_overlap.{ext}',dpi=200)
    plt.close(fig)
    print(summary.to_string(index=False))
if __name__=='__main__':main()
