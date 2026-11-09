#!/usr/bin/env python3
"""Plot mapping accuracy and conditional seed intervals for the ST2 prefix study."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent/'prefix_experiments'
def main():
    diagnostics=pd.read_csv(ROOT/'fugw_diagnostics.csv');intervals=pd.read_csv(ROOT/'intervals.csv')
    names=['no_prefix','clustering','query_document'];labels=['No prefix','clustering / clustering','query / document']
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    g=diagnostics.groupby('model').candidate_positive_rate.mean().reindex(names)
    axes[0].barh(np.arange(3),g,color=['#888888','#238b8d','#c27d35']);axes[0].set_yticks(np.arange(3),labels);axes[0].set_xlim(0,1);axes[0].set_xlabel('Mean mapping accuracy');axes[0].set_title('All 108 conditions')
    for ax,(quantity,title) in zip(axes[1:],[('C_given_pi','Add C to pi'),('M_given_pi','Add M to pi')]):
        g=intervals[intervals.scope.eq('all_common')&intervals.metric.eq('brier')&intervals.quantity.eq(quantity)].set_index('model').loc[names]
        for y,(_,row) in enumerate(g.iterrows()):
            color='#238b8d' if row.ci_low>0 else '#c26050' if row.ci_high<0 else '#888888'
            ax.errorbar(row['mean'],y,xerr=[[row['mean']-row.ci_low],[row.ci_high-row['mean']]],fmt='o',capsize=3,color=color)
        ax.axvline(0,ls='--',color='black',lw=.8);ax.set_yticks(np.arange(3),labels);ax.set_title(title);ax.set_xlabel('Paired Brier reduction (95% CI)');ax.grid(axis='x',alpha=.2)
    for ax in axes:ax.invert_yaxis()
    fig.suptitle('ModernBERT ST2: input-prefix experiment');fig.tight_layout(rect=[0,.05,1,.95]);fig.text(.5,.015,'Mapping accuracy: all conditions. Brier effects: common learnable conditions; conditional split-seed CIs.',ha='center',fontsize=8)
    for ext in ['png','pdf']:fig.savefig(ROOT/f'prefix_comparison.{ext}',dpi=220)
    plt.close(fig)
if __name__=='__main__':main()
