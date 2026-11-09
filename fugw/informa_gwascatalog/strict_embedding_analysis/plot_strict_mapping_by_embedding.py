#!/usr/bin/env python3
"""Group existing strict test predictions by embedding identifier and sample fraction.
Requires plot_strict_mapping_evaluation.py beside this script. No refitting.
"""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_strict_mapping_evaluation import analyze, save, COLORS

PATTERN=re.compile(r'^Informa_(?P<source>.+)_features_to_GWAScatalog_(?P<target>.+)_features_llmjudge_openai$')

def model_from_path(path):
    # Input stem is the grandparent folder of strict/predictions.csv.
    name=path.parent.parent.name
    match=PATTERN.fullmatch(name)
    if not match:
        raise ValueError(f'Cannot identify embedding from {name}; expected Informa_<model>_features_to_GWAScatalog_<model>_features_llmjudge_openai')
    source,target=match.group('source','target')
    return source if source==target else source+'__to__'+target

def learning_curve(table, folder, title):
    t=table.copy(); t['fraction_numeric']=pd.to_numeric(t.sample_frac,errors='coerce')
    if t.fraction_numeric.isna().any(): return
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for variant,g in t.groupby('variant',sort=False):
        g=g.sort_values('fraction_numeric')
        for ax,metric in zip(axes.flat,['brier','log_loss','calibration_intercept','calibration_slope']):
            ax.plot(g.fraction_numeric,g[metric],'o-',label=variant,color=COLORS[variant])
            ax.set(xlabel='Fraction of development pool used',ylabel=metric)
            if metric in ['calibration_intercept','calibration_slope']:
                ax.axhline(0 if metric.endswith('intercept') else 1,color='black',ls=':',lw=1)
            ax.legend()
    fig.suptitle(title); save(fig,folder/'strict_learning_curve')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root-dir',type=Path,default=Path('llmjudge_openai_sample_frac_sweep'))
    p.add_argument('--output-dir',type=Path,default=Path('strict_embedding_figures'))
    p.add_argument('--models',default=None,help='Comma-separated identifiers; omitted means discover all.')
    p.add_argument('--n-bins',type=int,default=10)
    p.add_argument('--threshold-step',type=float,default=.01)
    a=p.parse_args()
    if a.n_bins<1 or not 0<a.threshold_step<=1:p.error('Invalid bins or threshold step')
    files=sorted(a.root_dir.rglob('strict/predictions.csv'))
    if not files:p.error('No strict/predictions.csv found')
    requested=set(a.models.split(',')) if a.models else None
    groups={}; audit=[]; seen=set(); per_file_metrics=[]
    for path in files:
        model=model_from_path(path); seen.add(model)
        if model == "modernbert":continue  # Excluded duplicate.
        if requested and model not in requested:continue
        relative=path.relative_to(a.root_dir).as_posix()
        m=re.search(r'(?:^|/)sample_frac_([0-9.]+)(?:/|$)',relative)
        fraction=m.group(1) if m else 'single_run'
        d=pd.read_csv(path)
        required={'index','split','relation','raw_pred_prob','calibrated_pred_prob'}
        if not required<=set(d):raise ValueError(f'{path}: missing {required-set(d)}')
        if d['index'].duplicated().any():raise ValueError(f'{path}: duplicate row ID')
        d=d[d.split=='test'].copy()
        d.relation=d.relation.fillna('').astype(str).str.strip().str.lower()
        valid=d.relation.isin(['yes','related','no']); excluded=int((~valid).sum()); d=d[valid].copy()
        if d.empty:raise ValueError(f'{path}: no eligible test rows')
        for col in ['raw_pred_prob','calibrated_pred_prob']:
            d[col]=pd.to_numeric(d[col],errors='raise')
            if not (np.isfinite(d[col]).all() and d[col].between(0,1).all()):raise ValueError(f'{path}: invalid probabilities')
        d['source_prediction_file']=relative
        groups.setdefault((model,fraction),[]).append(d)
        audit.append({'embedding_model':model,'sample_frac':fraction,'prediction_file':relative,'n_test':len(d),'excluded_test_rows':excluded})
        metric_file=path.with_name('metrics.csv')
        if metric_file.exists():
            metrics=pd.read_csv(metric_file)
            if 'variant' not in metrics:raise ValueError(f'{metric_file}: missing variant')
            metrics['embedding_model']=model; metrics['sample_frac']=fraction; metrics['prediction_file']=relative
            per_file_metrics.append(metrics)
    if requested and requested-seen:raise ValueError(f'Requested models not found: {sorted(requested-seen)}')
    if not groups:raise ValueError('No selected inputs')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(audit).to_csv(a.output_dir/'input_audit.csv',index=False)
    thresholds=np.unique(np.r_[np.arange(0,1,a.threshold_step),1.]); summary=[]
    for (model,fraction),frames in sorted(groups.items()):
        folder=a.output_dir/model/('sample_frac_'+fraction)
        metrics=analyze(pd.concat(frames,ignore_index=True),folder,a.n_bins,thresholds,
                        f'{model} | sample fraction {fraction} | pooled occurrences')
        summary.extend({'embedding_model':model,'sample_frac':fraction,'n_input_files':len(frames),**r} for r in metrics)
        print(f'{model} / {fraction}: {len(frames)} input configurations')
    table=pd.DataFrame(summary);table.to_csv(a.output_dir/'strict_pooled_metrics_by_embedding.csv',index=False)
    for model,t in table.groupby('embedding_model'):
        t.to_csv(a.output_dir/model/'strict_metrics_all_fractions.csv',index=False)
        learning_curve(t,a.output_dir/model,model+' | pooled strict diagnostics')
    # Preserve previous per-configuration diagnostics: mean/median are descriptive,
    # and do not equal a calibration regression on pooled candidates.
    if per_file_metrics:
        macro=pd.concat(per_file_metrics,ignore_index=True)
        macro.to_csv(a.output_dir/'strict_per_configuration_metrics.csv',index=False)
        columns=['brier','log_loss','calibration_intercept','calibration_slope']
        stats=macro.groupby(['embedding_model','sample_frac','variant'])[columns].agg(['count','mean','median','std'])
        stats.columns=['_'.join(col) for col in stats.columns]
        stats.reset_index().to_csv(a.output_dir/'strict_macro_diagnostics_by_embedding.csv',index=False)
    print(f'Saved {len(groups)} model/fraction groups to {a.output_dir}')
if __name__=='__main__':main()
