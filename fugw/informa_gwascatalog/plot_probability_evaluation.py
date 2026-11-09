#!/usr/bin/env python3
"""Plot existing group_metrics.csv without refitting or re-estimating CIs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = [('brier','Brier score',-1),('log_loss','Log loss',-1),
           ('calibration_intercept','Calibration intercept',-1),
           ('calibration_slope','Calibration slope',-1),
           ('precision','Precision',None),('recall','Recall',None),
           ('adoption_rate','Adoption rate',None),('mismatch_rate','Mismatch rate',None)]
STAGES = {'raw':('Before calibration','#5479a8'), 'calibrated':('After calibration','#df8537'),
          'delta_calibrated_minus_raw':('After minus before','#528b64')}


def save(fig, out, stem, records, description):
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(out/(stem+'.'+ext),dpi=180,bbox_inches='tight')
    records.append({'figure':stem,'description':description})
    plt.close(fig)


def band(ax, d, x, label, color=None):
    d=d.sort_values(x)
    line, = ax.plot(d[x],d.estimate,'o-',label=label,color=color,markersize=3)
    color = line.get_color()
    ax.vlines(d[x],d.ci_low,d.ci_high,color=color,alpha=.55,linewidth=1)
    ax.fill_between(d[x].to_numpy(float),d.ci_low.to_numpy(float),d.ci_high.to_numpy(float),alpha=.15,color=color)


def run(data, out, threshold):
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    for seed, block in data.groupby('seed',dropna=False):
        sid=str(seed).replace('.','p')
        for metric,title,coordinate in METRICS:
            coord=threshold if coordinate is None else coordinate
            d=block[(block.metric==metric)&np.isclose(block.coordinate,coord)].copy()
            if d.empty: continue
            name=metric+('_t'+str(threshold).replace('.','p') if coordinate is None else '')
            # Overall trends by training fraction, including paired calibration differences.
            overall=d[d.level=='overall']
            if not overall.empty:
                fig,ax=plt.subplots(1,2,figsize=(10,4))
                for stage,(label,color) in STAGES.items():
                    s=overall[overall.stage==stage]
                    band(ax[0 if stage!='delta_calibrated_minus_raw' else 1],s,'sample_frac',label,color)
                ideal=1 if metric=='calibration_slope' else 0 if metric=='calibration_intercept' else None
                if ideal is not None: ax[0].axhline(ideal,color='grey',ls='--',lw=1)
                ax[1].axhline(0,color='grey',ls='--',lw=1)
                for a in ax: a.set_xlabel('Training sample fraction');a.legend(fontsize=8);a.grid(alpha=.2)
                ax[0].set_ylabel(title);ax[1].set_ylabel('After minus before')
                fig.suptitle(f'Overall: {title}; seed={seed}'+(f'; threshold={threshold}' if coordinate is None else ''))
                save(fig,out,f'overall_{name}_seed_{sid}',records,'Equal-run mean; shading: pointwise confidence interval')
            # Compare models using common stage and sample fraction.
            model=d[d.level=='model']
            if not model.empty:
                fig,axes=plt.subplots(1,3,figsize=(15,4),squeeze=False)
                for ax,(stage,(label,_)) in zip(axes[0],STAGES.items()):
                    for m,s in model[model.stage==stage].groupby('model',dropna=False):
                        band(ax,s,'sample_frac',str(m))
                    if stage.startswith('delta'): ax.axhline(0,color='grey',ls='--',lw=1)
                    ax.set(xlabel='Training sample fraction',ylabel=title,title=label);ax.grid(alpha=.2)
                    ax.legend(fontsize=7)
                fig.suptitle(f'Model comparison: {title}; seed={seed}')
                save(fig,out,f'model_{name}_seed_{sid}',records,'Descriptive model-stratified results; no model difference test')
            # FUGW effects: vary one parameter, hold other parameters and fraction fixed.
            fugw=d[d.level=='fugw']
            for parameter in ['epsilon','rho','alpha']:
                fixed=[p for p in ['epsilon','rho','alpha'] if p!=parameter]
                for i,(key,g) in enumerate(fugw.groupby(['sample_frac']+fixed,dropna=False)):
                    g=g.copy();g[parameter]=pd.to_numeric(g[parameter],errors='coerce')
                    if g[parameter].isna().any():
                        raise ValueError(f'{parameter} must be numeric for parameter curves')
                    fig,axes=plt.subplots(1,2,figsize=(10,4))
                    for stage,(label,color) in STAGES.items():
                        band(axes[0 if stage!='delta_calibrated_minus_raw' else 1],g[g.stage==stage],parameter,label,color)
                    axes[1].axhline(0,color='grey',ls='--',lw=1)
                    for ax in axes: ax.set_xlabel(parameter);ax.legend(fontsize=8);ax.grid(alpha=.2)
                    axes[0].set_ylabel(title);axes[1].set_ylabel('After minus before')
                    fig.suptitle('FUGW: '+title+' | '+', '.join(f'{c}={v}' for c,v in zip(['sample_frac']+fixed,key)))
                    save(fig,out,f'fugw_{parameter}_{name}_seed_{sid}_{i:03d}',records,
                         'Other two FUGW parameters and sample fraction fixed; equal-run mean over models')
            # Matrix of model × exact FUGW tuple, annotated with estimates and CI.
            interaction=d[d.level=='model_fugw'].copy()
            interaction['setting']=interaction.apply(lambda r:f"eps={r.epsilon}, rho={r.rho}, alpha={r.alpha}",axis=1)
            for i,((frac,stage),g) in enumerate(interaction.groupby(['sample_frac','stage'],dropna=False)):
                values=g.pivot(index='model',columns='setting',values='estimate')
                lower=g.pivot(index='model',columns='setting',values='ci_low').reindex_like(values)
                upper=g.pivot(index='model',columns='setting',values='ci_high').reindex_like(values)
                # Paginate rather than shrink many labels into unreadable cells.
                for start in range(0,len(values.columns),6):
                    v=values.iloc[:,start:start+6];lo=lower.iloc[:,start:start+6];hi=upper.iloc[:,start:start+6]
                    fig,ax=plt.subplots(figsize=(max(7,2.7*len(v.columns)),max(3,1.0*len(v)+1.7)))
                    arr=v.to_numpy(float)
                    limit=np.nanmax(np.abs(values.to_numpy(float))) if np.isfinite(values.to_numpy(float)).any() else 1
                    opts={'cmap':'coolwarm','vmin':-max(limit,1e-8),'vmax':max(limit,1e-8)} if stage.startswith('delta') else {'cmap':'viridis'}
                    img=ax.imshow(np.ma.masked_invalid(arr),aspect='auto',**opts)
                    for r in range(len(v)):
                        for c in range(len(v.columns)):
                            text=f'{arr[r,c]:.3f}\n[{lo.iloc[r,c]:.3f}, {hi.iloc[r,c]:.3f}]' if np.isfinite(arr[r,c]) else 'NA'
                            ax.text(c,r,text,ha='center',va='center',fontsize=8,
                                    bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=2))
                    ax.set_xticks(range(len(v.columns)),v.columns,rotation=25,ha='right',fontsize=8)
                    ax.set_yticks(range(len(v)),v.index)
                    fig.colorbar(img,ax=ax,label=title)
                    ax.set_title(f'Model × FUGW: {title} | fraction={frac} | {STAGES[stage][0]} | seed={seed}')
                    save(fig,out,f'model_fugw_{name}_seed_{sid}_{i:03d}_page_{start//6:02d}',records,
                         'Cells: estimate [CI low, CI high]; descriptive strata, not an interaction test')
    pd.DataFrame(records).to_csv(out/'figure_index.csv',index=False)
    data.to_csv(out/'figure_source_metrics.csv',index=False)
    print(f'Saved {len(records)} figures (PNG and PDF) to {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metrics-csv',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=Path('comparison_figures'))
    p.add_argument('--threshold',type=float,default=.5)
    args=p.parse_args()
    data=pd.read_csv(args.metrics_csv)
    required={'seed','level','sample_frac','model','epsilon','rho','alpha','metric','coordinate','stage','estimate','ci_low','ci_high'}
    if not required.issubset(data): raise ValueError(f'Missing columns: {required-set(data)}')
    if not ((data.metric=='precision')&np.isclose(data.coordinate,args.threshold)).any():
        raise ValueError('Requested threshold is absent from the evaluated metrics')
    if data.duplicated(['seed','level','sample_frac','model','epsilon','rho','alpha','metric','coordinate','stage']).any():
        raise ValueError('Duplicate strata: use one coherent summary CSV')
    run(data,args.output_dir,args.threshold)

if __name__=='__main__': main()
