#!/usr/bin/env python3
"""Combine only completed real-model runs, distinguishing partial from all-eight."""
from pathlib import Path
import argparse,hashlib,json
import pandas as pd
BASE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results-root',type=Path,default=BASE/'results_by_model_convergence');p.add_argument('--output-dir',type=Path,default=BASE/'results_available');p.add_argument('--no-plots',action='store_true');a=p.parse_args()
    requested=list(json.loads((BASE/'config/models.json').read_text()));completed=[];frames=[];origins=[];reference=None
    comparison=['feature_normalization','conditions_sha256','script_sha256','alphas','rho','epsilon','train_frac','eval_frac','label_seeds','cs','cv_folds','nits_bcd','nits_uot','tol_uot','tol_bcd','tol_loss']
    for model in requested:
        directory=a.results_root/model;completion=directory/'completion.json'
        if not completion.exists() or json.loads(completion.read_text()).get('status')!='completed':continue
        config=json.loads((directory/'config.json').read_text());settings={k:config.get(k) for k in comparison}
        if reference is None:reference=settings
        if reference!=settings:raise ValueError(f'Incomparable evaluation settings for {model}')
        path=directory/'evaluation_summary.csv';frame=pd.read_csv(path)
        if set(frame.model)!={model}:raise ValueError('Unexpected model labels')
        frames.append(frame);completed.append(model);origins.append(dict(model=model,summary=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    status=dict(requested_models=requested,completed_models=completed,unavailable_models=sorted(set(requested)-set(completed)),status='completed' if len(completed)==len(requested) else 'partial',origins=origins)
    (BASE/'comparison_status.json').write_text(json.dumps(status,indent=2)+'\n')
    if not frames:print('No completed real-model simulation yet.');return
    a.output_dir.mkdir(parents=True,exist_ok=True);summary=pd.concat(frames,ignore_index=True)
    summary.to_csv(a.output_dir/'evaluation_summary.csv',index=False)
    completion=dict(status='completed',models=completed,requested_models=requested,unavailable_models=status['unavailable_models'],records=len(summary),scope='all eight models' if status['status']=='completed' else 'completed subset only; full eight-model comparison incomplete')
    (a.output_dir/'completion.json').write_text(json.dumps(completion,indent=2)+'\n');(a.output_dir/'provenance.json').write_text(json.dumps(dict(**status,shared_evaluation_settings=reference),indent=2)+'\n')
    if not a.no_plots:
        from summarize_results import summarize
        summarize(a.output_dir)
    print(json.dumps(status,indent=2))
if __name__=='__main__':main()
