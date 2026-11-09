#!/usr/bin/env python3
"""Plot paired Brier reduction and conditional split-seed confidence intervals."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent/'results_corrected_confidence_intervals'
def main():
    frame=pd.read_csv(BASE/'intervals.csv');frame=frame[frame.metric.eq('brier')]
    names=['BCmodernbertST','bgem3dense','clinicalmodernbert','modernbertST1','modernbertST2','openai']
    contrasts=[('C_given_pi','Add C to pi'),('M_given_pi','Add M to pi'),('C_given_piM','Add C to pi+M'),('M_given_piC','Add M to pi+C')]
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharey=True)
    for ax,(contrast,title) in zip(axes.flat,contrasts):
        g=frame[frame.quantity.eq(contrast)].set_index('model').loc[names]
        for y,(_,r) in enumerate(g.iterrows()):
            color='#19876c' if r.ci_low>0 else '#bd4c4c' if r.ci_high<0 else '#707070'
            ax.errorbar(r['mean'],y,xerr=[[r['mean']-r.ci_low],[r.ci_high-r['mean']]],fmt='o',capsize=3,color=color)
        ax.axvline(0,color='black',lw=.8,ls='--');ax.set_yticks(np.arange(len(names)),names);ax.set_title(title);ax.set_xlabel('Paired Brier reduction (positive = improvement)');ax.grid(axis='x',alpha=.2)
    axes[0,0].invert_yaxis()
    fig.suptitle('Corrected simulation: mean and 95% conditional split-seed CI')
    fig.tight_layout(rect=[0,.04,1,.95]);fig.text(.5,.015,'20 split/CV seeds; paired bootstrap. Fixed common conditions; not population CIs.',ha='center',fontsize=9)
    for extension in ['png','pdf']:fig.savefig(BASE/f'paired_brier_gain_ci.{extension}',dpi=220)
    plt.close(fig)
if __name__=='__main__':main()
