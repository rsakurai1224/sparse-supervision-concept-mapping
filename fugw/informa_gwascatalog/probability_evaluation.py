"""Conditional, paired bootstrap evaluation of held-out LLM judge labels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def calibration_fit(y, p):
    # Diagnostic joint intercept/slope, distinct from the applied prevalence shift.
    if len(np.unique(y)) < 2 or np.ptp(p) < 1e-12:
        return np.nan, np.nan
    z = logit(np.clip(p, 1e-12, 1-1e-12))
    if z[y == 0].max() <= z[y == 1].min() or z[y == 1].max() <= z[y == 0].min():
        return np.nan, np.nan  # complete/quasi separation: no finite MLE
    X = np.column_stack([np.ones(len(y)), z])
    fit = minimize(lambda b: np.mean(np.logaddexp(0, X@b)-y*(X@b)),
                   [0., 1.], jac=lambda b: X.T@(expit(X@b)-y)/len(y), method='BFGS')
    return tuple(fit.x) if fit.success and np.max(np.abs(fit.x)) < 100 else (np.nan, np.nan)


def metrics(y, p, thresholds, bins):
    p = np.clip(p, 1e-12, 1-1e-12)
    a, b = calibration_fit(y, p)
    out = {('brier', -1.): np.mean((p-y)**2),
           ('log_loss', -1.): np.mean(-y*np.log(p)-(1-y)*np.log1p(-p)),
           ('calibration_intercept', -1.): a, ('calibration_slope', -1.): b}
    for t in thresholds:
        take = p >= t
        n = take.sum()
        precision = y[take].mean() if n else np.nan
        out.update({('precision', t): precision,
                    ('recall', t): y[take].sum()/y.sum() if y.sum() else np.nan,
                    ('adoption_rate', t): take.mean(),
                    ('mismatch_rate', t): 1-precision})
    for i in range(bins):
        m = (p >= i/bins) & (p < (i+1)/bins if i < bins-1 else p <= 1)
        out[('bin_observed_rate', i/bins)] = y[m].mean() if m.any() else np.nan
        out[('bin_mean_probability', i/bins)] = p[m].mean() if m.any() else np.nan
        out[('bin_fraction', i/bins)] = m.mean()
    return out


def evaluate(prediction, truth, output, meta, options):
    pred = pd.read_csv(prediction)
    joined = pred.merge(truth[['index', 'evaluation_label']], on='index', validate='1:1')
    joined = joined.dropna(subset=['evaluation_label'])
    if joined.empty:
        raise ValueError('No held-out recognized judge labels for evaluation')
    y = joined.evaluation_label.to_numpy(dtype=int)
    ps = joined[['raw_pred_prob', 'calibrated_pred_prob']].to_numpy()
    rng = np.random.default_rng(options['seed'])
    # Optional source/entity cluster; rows belonging to a source are resampled together.
    cluster_col = options.get('cluster_col')
    if cluster_col:
        mapping = truth.set_index('index')[cluster_col]
        clusters = joined['index'].map(mapping)
        if clusters.isna().any():
            raise ValueError('Missing bootstrap cluster IDs')
        units = [np.flatnonzero(clusters.to_numpy() == c) for c in clusters.unique()]
    else:
        units = [np.array([i]) for i in range(len(y))]
    keys = None
    points, boot = [], []
    for j in range(2):
        d = metrics(y, ps[:,j], options['thresholds'], options['bins'])
        keys = list(d)
        points.append(list(d.values()))
    for _ in range(options['bootstrap']):
        idx = np.concatenate([units[i] for i in rng.integers(len(units), size=len(units))])
        boot.append([list(metrics(y[idx], ps[idx,j], options['thresholds'], options['bins']).values()) for j in range(2)])
    boot = np.asarray(boot)
    records = []
    alpha = (1-options['confidence'])/2
    for j, stage in enumerate(['raw', 'calibrated', 'delta_calibrated_minus_raw']):
        values = np.asarray(points[j]) if j < 2 else np.asarray(points[1])-points[0]
        samples = boot[:,j,:] if j < 2 else boot[:,1,:]-boot[:,0,:]
        for k, (metric, coord) in enumerate(keys):
            finite = samples[:,k][np.isfinite(samples[:,k])]
            lo, hi = np.quantile(finite, [alpha,1-alpha]) if len(finite) else [np.nan,np.nan]
            records.append({**meta, 'stage':stage, 'metric':metric, 'coordinate':coord,
                            'estimate':values[k], 'ci_low':lo, 'ci_high':hi,
                            'valid_bootstraps':len(finite), 'n_eval':len(y),
                            'n_clusters':len(units)})
    frame = pd.DataFrame(records)
    frame.to_csv(output, index=False)
    np.savez_compressed(str(output)+'.npz', draws=np.concatenate([boot, (boot[:,1,:]-boot[:,0,:])[:,None,:]],axis=1))
    joined.to_csv(str(output).replace('_evaluation.csv','_evaluation_rows.csv'),index=False)
    return frame


def aggregate(root, output, confidence=.95, bootstrap=500, seed=42, files=None):
    files = sorted(files if files is not None else Path(root).rglob('*_evaluation.csv'))
    if not files:
        raise ValueError('No evaluation files found')
    frames = [pd.read_csv(p, keep_default_na=False).replace('', np.nan) for p in files]
    data = pd.concat(frames,ignore_index=True)
    data.to_csv(Path(output)/'per_run_metrics.csv',index=False)
    arrays = {str(p): np.load(str(p)+'.npz')['draws'] for p in files}
    for p,f in zip(files,frames):
        f['artifact_path']=str(p)
    data = pd.concat(frames,ignore_index=True)
    summaries = []
    rng = np.random.default_rng(seed)
    levels = {'overall':[], 'model':['model'], 'fugw':['epsilon','rho','alpha'],
              'model_fugw':['model','epsilon','rho','alpha']}
    for level, cols in levels.items():
        groups = data.groupby(['sample_frac','seed']+cols,dropna=False,sort=False)
        for group_key, group in groups:
            # Equal weight per input run, rather than allowing large CSVs to dominate.
            for (stage,metric,coord), part in group.groupby(['stage','metric','coordinate'],sort=False):
                point = pd.to_numeric(part.estimate,errors='coerce').to_numpy()
                draws = []
                stage_i = ['raw','calibrated','delta_calibrated_minus_raw'].index(stage)
                for _,row in part.iterrows():
                    f = frames[files.index(Path(row.artifact_path))]
                    k = f[(f.stage == stage)&(f.metric == metric)&(f.coordinate == coord)].index[0] % (len(f)//3)
                    draws.append(arrays[row.artifact_path][:,stage_i,k])
                estimates = []
                for _ in range(bootstrap):
                    chosen = rng.integers(len(draws),size=len(draws))
                    vals = [draws[i][rng.integers(len(draws[i]))] for i in chosen]
                    if np.isfinite(vals).any(): estimates.append(np.nanmean(vals))
                tail=(1-confidence)/2
                lo,hi=np.quantile(estimates,[tail,1-tail]) if estimates else (np.nan,np.nan)
                key = group_key if isinstance(group_key,tuple) else (group_key,)
                summaries.append(dict(zip(['sample_frac','seed']+cols,key)) | {
                    'level':level,'stage':stage,'metric':metric,'coordinate':coord,
                    'estimate':np.nanmean(point) if np.isfinite(point).any() else np.nan,
                    'ci_low':lo,'ci_high':hi,'n_runs':len(part),
                    'n_valid_runs':int(np.isfinite(point).sum()),'valid_bootstraps':len(estimates)})
    summary=pd.DataFrame(summaries)
    summary.to_csv(Path(output)/'group_metrics.csv',index=False)
    plot_summaries(summary,Path(output))
    return summary


def plot_summaries(summary, output):
    groupcols=['level','sample_frac','seed','model','epsilon','rho','alpha']
    for i,(key,g) in enumerate(summary.groupby(groupcols,dropna=False,sort=False)):
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for stage in ['raw','calibrated']:
            s=g[g.stage==stage]
            obs=s[s.metric=='bin_observed_rate'].sort_values('coordinate')
            prob=s[s.metric=='bin_mean_probability'].sort_values('coordinate')
            if len(obs):
                axes[0].plot(prob.estimate,obs.estimate,'o-',label=stage)
                axes[0].fill_between(prob.estimate.to_numpy(float),obs.ci_low.to_numpy(float),obs.ci_high.to_numpy(float),alpha=.15)
            risk=s[s.metric=='mismatch_rate'].sort_values('coordinate')
            coverage=s[s.metric=='adoption_rate'].sort_values('coordinate')
            axes[1].plot(coverage.estimate,risk.estimate,label=stage)
            axes[1].fill_between(coverage.estimate.to_numpy(float),risk.ci_low.to_numpy(float),risk.ci_high.to_numpy(float),alpha=.15)
        axes[0].plot([0,1],[0,1],'k--')
        axes[0].set(xlabel='Mean predicted probability',ylabel='Observed yes fraction',xlim=(0,1),ylim=(0,1))
        axes[1].set(xlabel='Adoption rate (p >= threshold)',ylabel='Mismatch rate among adopted',xlim=(0,1),ylim=(0,1))
        for ax in axes: ax.legend()
        fig.suptitle(' | '.join(f'{c}={v}' for c,v in zip(groupcols,key) if pd.notna(v)),fontsize=8)
        fig.tight_layout();fig.savefig(output/f'calibration_adoption_{i:04d}.png',dpi=160);plt.close(fig)
