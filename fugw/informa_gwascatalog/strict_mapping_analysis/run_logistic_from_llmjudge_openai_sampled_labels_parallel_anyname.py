#!/usr/bin/env python3
"""Fixed held-out evaluation; sample-frac is a fraction of the development pool.
Reference labels are LLM judgments, not independently verified human truth.
"""
import argparse
import importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.metrics import brier_score_loss, log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

POLICIES = {
    'strict': {'yes': 1, 'related': 0, 'no': 0},
    'broad': {'yes': 1, 'related': 1, 'no': 0},
    'inclusive': {'yes': 1, 'related': 1, 'possible': 1, 'possibly': 1, 'no': 0},
    'conservative': {'yes': 1, 'related': 0, 'possible': 0, 'possibly': 0, 'no': 0},
}

def diagnostic(y, p):
    z = logit(np.clip(p, 1e-12, 1-1e-12))
    def objective(ab):
        eta = ab[0] + ab[1]*z
        return np.sum(np.logaddexp(0, eta)-y*eta)
    fit = minimize(objective, [0., 1.], method='BFGS')
    # Separation has no finite unpenalized MLE; do not report huge coefficients.
    valid = fit.success and np.max(np.abs(fit.x)) < 50
    return {'brier': brier_score_loss(y,p), 'log_loss': log_loss(y,p,labels=[0,1]),
            'calibration_intercept': float(fit.x[0]) if valid else np.nan,
            'calibration_slope': float(fit.x[1]) if valid else np.nan,
            'calibration_fit_status': 'ok' if valid else 'failed_or_separated'}

def process(task):
    path, args = task
    try:
        spec = importlib.util.spec_from_file_location('calibration_module', args.logistic_script)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        df = pd.read_csv(path).reset_index(drop=True)
        rel = df.relation.fillna('').astype(str).str.strip().str.lower()
        features = args.covariate_cols.split(',')
        if any(c in {'relation','label','reference_label','index'} for c in features):
            raise ValueError('Truth/ID columns cannot be covariates')
        X = df[features].apply(pd.to_numeric, errors='raise')
        # Split independently of relation definition, identically for every fraction.
        rng = np.random.default_rng(args.random_state)
        order = rng.permutation(len(df))
        nt = max(1, int(len(df)*args.test_frac))
        nc = max(1, int(len(df)*args.calibration_frac))
        test, cal, dev = order[:nt], order[nt:nt+nc], order[nt+nc:]
        sampled = dev[:max(1,int(len(dev)*args.sample_frac))]
        out = Path(args.output_dir) / path.relative_to(Path(args.root_dir)).parent / path.stem
        out.mkdir(parents=True, exist_ok=True)
        summaries = []
        for policy in args.label_policies.split(','):
            folder = out/policy; folder.mkdir(exist_ok=True)
            y = rel.map(POLICIES[policy])
            train = sampled[y.iloc[sampled].notna().to_numpy()]
            evaluation = test[y.iloc[test].notna().to_numpy()]
            calibration = cal[y.iloc[cal].notna().to_numpy()]
            if len(train)==0 or len(evaluation)==0 or len(calibration)==0:
                raise ValueError(f'{policy}: empty eligible split')
            counts = y.iloc[train].value_counts()
            if len(counts)<2: raise ValueError(f'{policy}: training needs both classes')
            # Fixed C avoids preprocessing outside inner CV folds; C tuning is optional future work.
            config = argparse.Namespace(C=args.C, penalty='l2', l1_ratio=.5)
            model = module.build_model(config,len(train))
            model.fit(X.iloc[train], y.iloc[train].astype(int))
            raw = model.predict_proba(X)[:,1]
            pi = float(y.iloc[calibration].mean())
            module.check_positive_rate(pi)
            _, shift = module.calibrate_intercept_shift(raw[calibration],pi)
            calibrated = expit(logit(np.clip(raw,1e-12,1-1e-12))+shift)
            split = np.full(len(df),'development_unused',dtype=object)
            split[test]='test'; split[cal]='calibration'; split[train]='train'
            predictions = pd.DataFrame({'index':np.arange(len(df)), 'relation':rel,
                'reference_label':y, 'split':split,'raw_pred_prob':raw,
                'calibrated_pred_prob':calibrated})
            predictions.to_csv(folder/'predictions.csv',index=False)
            yy = y.iloc[evaluation].astype(int).to_numpy()
            metric_rows, bin_rows, threshold_rows, selective = [], [], [], []
            fig, ax = plt.subplots(); ax.plot([0,1],[0,1],'k--')
            for variant, prob in [('raw',raw),('calibrated',calibrated)]:
                pp = prob[evaluation]
                row = {'source':str(path),'policy':policy,'sample_frac':args.sample_frac,
                       'variant':variant,'n_train':len(train),'n_calibration':len(calibration),
                       'n_test':len(evaluation),'test_prevalence':float(yy.mean()),
                       'assumed_positive_rate':pi,'intercept_shift':shift,**diagnostic(yy,pp)}
                metric_rows.append(row); summaries.append(row)
                bins = np.minimum((pp*args.n_bins).astype(int),args.n_bins-1)
                points = []
                for b in range(args.n_bins):
                    m = bins==b
                    r={'variant':variant,'bin':b,'count':int(m.sum()),
                       'mean_probability':float(pp[m].mean()) if m.any() else np.nan,
                       'positive_fraction':float(yy[m].mean()) if m.any() else np.nan}
                    bin_rows.append(r)
                    if m.any(): points.append((r['mean_probability'],r['positive_fraction']))
                if points: ax.plot(*np.array(points).T,'o-',label=variant)
                for t in np.linspace(0,1,101):
                    accept = pp>=t; n=int(accept.sum()); tp=int(yy[accept].sum())
                    threshold_rows.append({'variant':variant,'threshold':t,'accepted':n,
                        'acceptance_rate':n/len(yy),'precision':tp/n if n else np.nan,
                        'recall':tp/yy.sum() if yy.sum() else np.nan,
                        'false_match_rate':1-tp/n if n else np.nan})
                # Two-sided automatic decisions; remaining candidates are deferred.
                for confidence in np.linspace(.5,1,51):
                    decided = (pp>=confidence)|(pp<=1-confidence)
                    n=int(decided.sum())
                    selective.append({'variant':variant,'confidence':confidence,
                        'decision_coverage':n/len(yy),'deferred_rate':1-n/len(yy),
                        'decision_error_rate':float(((pp[decided]>=.5)!=yy[decided]).mean()) if n else np.nan})
            ax.set(xlabel='Predicted probability',ylabel='Observed positive fraction',xlim=(0,1),ylim=(0,1)); ax.legend()
            fig.tight_layout(); fig.savefig(folder/'reliability.png',dpi=180); plt.close(fig)
            for name, rows in [('metrics',metric_rows),('reliability_bins',bin_rows),('thresholds',threshold_rows),('selective_decisions',selective)]:
                pd.DataFrame(rows).to_csv(folder/f'{name}.csv',index=False)
            fig, ax=plt.subplots()
            table=pd.DataFrame(threshold_rows)
            for variant,g in table.groupby('variant'):
                ax.plot(g.acceptance_rate,g.false_match_rate,label=variant)
            ax.set(xlabel='Acceptance rate',ylabel='False match rate among accepted'); ax.legend()
            fig.tight_layout(); fig.savefig(folder/'acceptance_risk.png',dpi=180); plt.close(fig)
        return summaries, None
    except Exception as e:
        return [], f'{path}: {type(e).__name__}: {e}'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root-dir',default='output'); p.add_argument('--output-dir',default='logistic_evaluation')
    p.add_argument('--logistic-script',default='prevalence_calibrated_logistic.py')
    p.add_argument('--name-glob',default='*_llmjudge_openai.csv')
    p.add_argument('--sample-frac',type=float,default=.1)
    p.add_argument('--random-state',type=int,default=42)
    p.add_argument('--test-frac',type=float,default=.2)
    p.add_argument('--calibration-frac',type=float,default=.2)
    p.add_argument('--covariate-cols',default='pi_score,m_source,c_source')
    p.add_argument('--label-policies',default='strict,broad,inclusive,conservative')
    p.add_argument('--C',type=float,default=1.)
    p.add_argument('--n-bins',type=int,default=10); p.add_argument('--n-jobs',type=int,default=4)
    p.add_argument('--overwrite',action='store_true',help='Compatibility flag; evaluation outputs are regenerated.')
    a=p.parse_args()
    if not (0<a.sample_frac<=1 and 0<a.test_frac<1 and 0<a.calibration_frac<1 and a.test_frac+a.calibration_frac<1): p.error('Invalid fractions')
    if a.C<=0 or a.n_bins<1 or a.n_jobs<1: p.error('C, bins and jobs must be positive')
    if not set(a.label_policies.split(','))<=set(POLICIES): p.error('Unknown label policy')
    files=sorted(Path(a.root_dir).rglob(a.name_glob))
    if not files: p.error('No input CSV files found')
    rows=[]; errors=[]
    with ProcessPoolExecutor(max_workers=a.n_jobs) as pool:
        for metrics,error in pool.map(process,[(f,a) for f in files]):
            rows.extend(metrics)
            if error: errors.append(error); print(error)
    Path(a.output_dir).mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(a.output_dir)/'evaluation_summary.csv',index=False)
    if errors: raise SystemExit(f'{len(errors)} files failed; inspect printed errors and partial outputs')
if __name__=='__main__': main()
