#!/usr/bin/env python3
"""Matched feature ablation using the existing fixed MeSH evaluation split.

Raw pi ranking + all seven nonempty logistic feature subsets; raw/calibrated
probabilities. Uses fold-local preprocessing and identical CV folds for subsets.
No FUGW computation, API calls, or modification of existing experiment outputs.
"""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from compare_sample_fractions import make_split

BASE = Path(__file__).resolve().parent
FEATURES = {'pi': 'pi_score', 'C': 'c_source', 'M': 'm_source'}
COMBINATIONS = {'+'.join(keys): [FEATURES[k] for k in keys]
                for n in (1, 2, 3) for keys in itertools.combinations(FEATURES, n)}
VERSION = 1


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temp, index=False)
    temp.replace(path)


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def calibrate(probability, prevalence):
    from scipy.special import expit, logit
    from scipy.optimize import brentq
    logits = logit(np.clip(probability, 1e-12, 1 - 1e-12))
    shift = brentq(lambda c: expit(logits + c).mean() - prevalence, -100, 100)
    return expit(logits + shift), float(shift)


def score_metrics(y, score, prevalence, ks, probability=False, tie_seed=2026):
    from sklearn.metrics import (roc_auc_score, average_precision_score,
                                 brier_score_loss, log_loss, precision_recall_fscore_support)
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(y) != len(score) or not np.isfinite(score).all():
        raise ValueError('Incomplete/nonfinite evaluation scores')
    both = len(np.unique(y)) == 2
    # Raw CSVs are already sorted by pi. Retaining that order at ties would
    # accidentally give constant-C models the benefit of the pi ranking.
    # Use the same label-independent random tie order for every model/stage.
    tie_order = np.random.default_rng(tie_seed).permutation(len(y))
    order = np.lexsort((tie_order, -score))
    out = {'n_eval': len(y), 'positive_rate_eval': float(y.mean()),
           'roc_auc': float(roc_auc_score(y, score)) if both else np.nan,
           'ap': float(average_precision_score(y, score)) if both else np.nan}
    out['ap_lift'] = out['ap'] / y.mean() if both else np.nan
    for k in ks:
        out[f'precision_at_{k}'] = float(y[order[:k]].mean()) if len(y) >= k else np.nan
    prediction = np.zeros(len(y), dtype=int)
    prediction[order[:int(round(prevalence * len(y)))]] = 1
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, prediction, average='binary', zero_division=0)
    out.update(accuracy_top_prevalence=float((prediction == y).mean()),
               precision_top_prevalence=float(precision), recall_top_prevalence=float(recall),
               f1_top_prevalence=float(f1))
    out.update(brier=np.nan, log_loss=np.nan, calibration_bias=np.nan, accuracy_at_half=np.nan)
    if probability:
        out.update(brier=float(brier_score_loss(y, score)),
                   log_loss=float(log_loss(y, score, labels=[0, 1])),
                   calibration_bias=float(score.mean() - y.mean()),
                   accuracy_at_half=float(((score >= .5) == y).mean()))
    return out


def fit_features(train, evaluation, y_train, columns, folds, args):
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(penalty='l2', solver='lbfgs', max_iter=10000,
                                          class_weight=args.class_weight, random_state=args.cv_seed)),
    ])
    search = GridSearchCV(pipeline, {'classifier__C': args.cs}, cv=folds,
                          scoring='neg_log_loss', n_jobs=1, error_score='raise', refit=True)
    search.fit(train[columns], y_train)
    probability = search.predict_proba(evaluation[columns])[:, 1]
    best = search.best_estimator_
    classifier = best.named_steps['classifier']
    return probability, {'best_C': float(search.best_params_['classifier__C']),
                         'cv_neg_log_loss': float(search.best_score_),
                         'features': columns, 'intercept': classifier.intercept_.tolist(),
                         'standardized_coefficients': classifier.coef_.tolist(),
                         'scaler_mean': best.named_steps['scaler'].mean_.tolist(),
                         'scaler_scale': best.named_steps['scaler'].scale_.tolist()}


def load_checkpoint(folder, expected):
    checkpoint = folder / 'checkpoint.json'
    if not checkpoint.is_file():
        return None
    try:
        saved = json.loads(checkpoint.read_text())
        if saved['identity'] != expected or saved['status'] != 'completed':
            return None
        for name, checksum in saved['files'].items():
            if digest(folder / name) != checksum:
                return None
        metrics = pd.read_csv(folder / 'metrics.csv')
        if len(metrics) != 1 + 2 * len(COMBINATIONS):
            return None
        return metrics.to_dict('records')
    except (KeyError, ValueError, OSError, pd.errors.ParserError):
        return None


def run_input(payload):
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits
    args, split_config, item = payload
    path = Path(item['path'])
    if digest(path) != item['sha256']:
        raise ValueError(f'Input changed after manifest creation: {path}')
    frame = pd.read_csv(path)
    required = {'source_label', 'target_label', *FEATURES.values()}
    if required - set(frame) or 'index' in frame:
        raise ValueError(f'Invalid raw matching CSV columns: {path}')
    if frame[['source_label', 'target_label']].isna().any().any():
        raise ValueError(f'Missing truth identifiers: {path}')
    if not np.isfinite(frame[list(FEATURES.values())].to_numpy(dtype=float)).all():
        raise ValueError(f'Nonfinite features: {path}')
    frame.insert(0, 'index', np.arange(len(frame)))
    evaluation_ids, training = make_split(len(frame), split_config['eval_frac'],
                                         split_config['eval_seed'], args.seeds, args.sample_fracs)
    source_folder = args.experiment_dir / path.parent.name / path.stem
    saved_ids = pd.read_csv(source_folder / 'evaluation_indices.csv')['index'].to_numpy()
    if not np.array_equal(evaluation_ids, saved_ids):
        raise ValueError(f'Saved evaluation split differs: {source_folder}')
    evaluation = frame.iloc[evaluation_ids].copy()
    pd.testing.assert_frame_equal(
        evaluation.reset_index(drop=True), pd.read_csv(source_folder / 'evaluation_labels.csv'),
        check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-15)
    truth = (evaluation.source_label == evaluation.target_label).to_numpy(dtype=int)
    output = args.output_dir / path.parent.name / path.stem
    atomic_csv(evaluation[['index']], output / 'evaluation_indices.csv')
    records = []
    for (seed, fraction), train_ids in training.items():
        folder = output / f'seed{seed}' / f'frac{fraction:g}'
        identity = dict(input_sha256=item['sha256'], seed=seed, sample_frac=fraction,
                        n_train=len(train_ids), n_eval=len(evaluation_ids))
        cached = load_checkpoint(folder, identity)
        if cached is not None:
            records.extend(cached)
            continue
        train = frame.iloc[train_ids]
        y_train = (train.source_label == train.target_label).to_numpy(dtype=int)
        counts = np.bincount(y_train, minlength=2)
        if counts.min() < args.cv_folds:
            raise ValueError(f'{path}, seed={seed}, fraction={fraction}: '
                             f'class counts {counts.tolist()} cannot support {args.cv_folds} CV folds')
        prevalence = float(y_train.mean())
        folds = list(StratifiedKFold(n_splits=args.cv_folds, shuffle=True,
                                     random_state=args.cv_seed).split(train, y_train))
        common = dict(input_file=str(path), pattern=path.parent.name,
                      truepairs=item['truepairs'], seed=seed, sample_frac=fraction,
                      n_train=len(train_ids), train_positive_rate=prevalence)
        condition = []
        baseline = dict(common, model='raw_pi', stage='score', best_C=np.nan, intercept_shift=np.nan)
        baseline.update(score_metrics(truth, evaluation.pi_score, prevalence, args.precision_ks,
                                      tie_seed=args.cv_seed))
        condition.append(baseline)
        predictions = evaluation[['index']].copy()
        predictions['truth'] = truth
        predictions['raw_pi'] = evaluation.pi_score.to_numpy()
        models = {}
        with threadpool_limits(limits=1):
            for name, columns in COMBINATIONS.items():
                raw, model_info = fit_features(train, evaluation, y_train, columns, folds, args)
                corrected, shift = calibrate(raw, prevalence)
                models[name] = dict(model_info, intercept_shift=shift)
                for stage, values in [('raw', raw), ('calibrated', corrected)]:
                    predictions[f'{name}__{stage}'] = values
                    record = dict(common, model=name, stage=stage,
                                  best_C=model_info['best_C'], intercept_shift=shift)
                    record.update(score_metrics(truth, values, prevalence, args.precision_ks,
                                                probability=True, tie_seed=args.cv_seed))
                    condition.append(record)
        atomic_csv(pd.DataFrame({'index': train_ids}), folder / 'training_indices.csv')
        atomic_csv(predictions, folder / 'predictions.csv')
        atomic_csv(pd.DataFrame(condition), folder / 'metrics.csv')
        atomic_json(models, folder / 'models.json')
        files = ['training_indices.csv', 'predictions.csv', 'metrics.csv', 'models.json']
        atomic_json({'identity': identity, 'status': 'completed',
                     'files': {name: digest(folder / name) for name in files}}, folder / 'checkpoint.json')
        records.extend(condition)
    print(f'Completed/resumed {path.parent.name}/{path.stem}', flush=True)
    return records


def summarize(summary, output, ks):
    metrics = ['roc_auc', 'ap', 'ap_lift', *[f'precision_at_{k}' for k in ks],
               'brier', 'log_loss', 'calibration_bias', 'accuracy_at_half',
               'accuracy_top_prevalence', 'precision_top_prevalence',
               'recall_top_prevalence', 'f1_top_prevalence']
    keys = ['input_file', 'pattern', 'truepairs', 'sample_frac', 'model', 'stage']
    by_input = summary.groupby(keys, dropna=False)[metrics].mean().reset_index()
    atomic_csv(by_input, output / 'seed_averaged_metrics.csv')
    by_input.groupby(['truepairs', 'sample_frac', 'model', 'stage'])[metrics].agg(
        ['mean', 'std', 'count']).to_csv(output / 'comparison_stats.csv')
    by_input.groupby(['sample_frac', 'model', 'stage'])[metrics].agg(
        ['mean', 'std', 'count']).to_csv(output / 'overall_stats.csv')
    pair_keys = ['input_file', 'pattern', 'truepairs', 'sample_frac']
    raw_pi = by_input[by_input.model == 'raw_pi'][pair_keys + metrics]
    paired = by_input[by_input.model != 'raw_pi'].merge(raw_pi, on=pair_keys, suffixes=('', '_baseline'), validate='many_to_one')
    for metric in metrics:
        paired[f'delta_{metric}'] = paired[metric] - paired[f'{metric}_baseline']
    atomic_csv(paired, output / 'paired_vs_raw_pi.csv')
    logistic_pi = by_input[by_input.model == 'pi'][pair_keys + ['stage'] + metrics]
    paired = by_input[~by_input.model.isin(['raw_pi', 'pi'])].merge(
        logistic_pi, on=pair_keys + ['stage'], suffixes=('', '_baseline'), validate='many_to_one')
    for metric in metrics:
        paired[f'delta_{metric}'] = paired[metric] - paired[f'{metric}_baseline']
    atomic_csv(paired, output / 'paired_vs_pi_logistic.csv')
    stages = summary[summary.model != 'raw_pi'].pivot(
        index=pair_keys + ['seed', 'model'], columns='stage', values=metrics)
    calibration = pd.DataFrame({f'delta_{m}': stages[(m, 'calibrated')] - stages[(m, 'raw')] for m in metrics})
    calibration.reset_index().to_csv(output / 'calibration_paired_differences.csv', index=False)
    plot_results(by_input, output)


def plot_results(frame, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected = frame[(frame.stage == 'calibrated') | (frame.model == 'raw_pi')]
    order = ['raw_pi', *COMBINATIONS]
    for fraction, subset in selected.groupby('sample_frac'):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        for ax, metric in zip(axes, ['roc_auc', 'ap']):
            for group, data in subset.groupby('truepairs'):
                values = data.groupby('model')[metric].mean().reindex(order)
                ax.plot(range(len(order)), values, marker='o', label=group)
            ax.set_xticks(range(len(order)), order, rotation=30, ha='right')
            ax.set(ylabel=metric, ylim=(0, 1))
            ax.grid(alpha=.2)
        axes[-1].legend(fontsize=8)
        fig.suptitle(f'Labelled fraction={fraction:g}; seeds averaged within each alignment, then settings averaged')
        fig.tight_layout()
        fig.savefig(output / f'feature_comparison_frac{fraction:g}.png', dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, default=BASE / 'sample_frac_experiments/openai')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--sample-fracs', type=float, nargs='+', default=[.05])
    parser.add_argument('--seeds', type=int, nargs='+', default=None, help='Default: all seeds from the existing split config')
    parser.add_argument('--precision-ks', type=int, nargs='+', default=[10, 50, 100])
    parser.add_argument('--cv-folds', type=int, default=5)
    parser.add_argument('--cv-seed', type=int, default=2026)
    parser.add_argument('--cs', type=float, nargs='+', default=np.logspace(-4, 4, 10).tolist())
    parser.add_argument('--class-weight', choices=['balanced', 'none'], default='balanced')
    parser.add_argument('--n-jobs', type=int, default=1, help='Parallel input conditions; each fit uses one CPU thread')
    parser.add_argument('--input-glob', default='alpha*_rho*_eps*/feat_source_truepairs*_to_feat_target_truepairs*.csv')
    parser.add_argument('--max-inputs', type=int, default=None, help='Limit inputs for a smoke run; use a separate output directory')
    args = parser.parse_args()
    args.experiment_dir = args.experiment_dir.resolve()
    config_path = args.experiment_dir / 'config.json'
    if not config_path.is_file():
        parser.error(f'Missing existing split config: {config_path}')
    split_config = json.loads(config_path.read_text())
    root = Path(split_config['root_dir'])
    args.output_dir = (args.output_dir or BASE / 'feature_ablation' / args.experiment_dir.name).resolve()
    if args.output_dir == args.experiment_dir or args.output_dir == root.resolve():
        parser.error('Use a separate output directory')
    args.seeds = sorted(set(split_config['seeds'] if args.seeds is None else args.seeds))
    args.sample_fracs = sorted(set(args.sample_fracs))
    args.precision_ks = sorted(set(args.precision_ks))
    args.cs = sorted(set(args.cs))
    if args.n_jobs < 1 or args.cv_folds < 2 or args.cv_seed < 0 or any(k < 1 for k in args.precision_ks):
        parser.error('Require n-jobs/K >= 1, cv-folds >= 2, cv-seed >= 0')
    if any(not np.isfinite(c) or c <= 0 for c in args.cs):
        parser.error('Regularization C values must be finite and positive')
    if not set(args.seeds) <= set(split_config['seeds']) or not set(args.sample_fracs) <= set(split_config['sample_fracs']):
        parser.error('Seeds/fractions must come from the existing experiment config')
    if args.max_inputs is not None and args.max_inputs < 1:
        parser.error('--max-inputs must be positive')
    args.class_weight = None if args.class_weight == 'none' else args.class_weight
    try:
        import sklearn
        import scipy
        import matplotlib
    except ImportError as exc:
        parser.error(f'Missing dependency: {exc}. Use a Python environment with numpy, pandas, scipy, scikit-learn, matplotlib.')
    original = pd.read_csv(args.experiment_dir / 'evaluation_summary.csv')
    ratios = set(original.truepairs)
    paths = [p for p in sorted(root.glob(args.input_glob))
             if any(f'feat_source_{ratio}_to_feat_target_{ratio}.csv' == p.name for ratio in ratios)]
    if args.max_inputs is not None:
        paths = paths[:args.max_inputs]
    if not paths:
        parser.error('No matching input files')
    items = [{'path': str(p.resolve()), 'sha256': digest(p),
              'truepairs': next(r for r in ratios if p.name == f'feat_source_{r}_to_feat_target_{r}.csv')} for p in paths]
    runtime = {'numpy': np.__version__, 'pandas': pd.__version__,
               'scipy': scipy.__version__, 'sklearn': sklearn.__version__}
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'n_jobs'}
    configuration.update(version=VERSION, split_config=split_config, inputs=items,
                         script_sha256=digest(__file__), split_code_sha256=digest(BASE / 'compare_sample_fractions.py'),
                         versions=runtime, feature_combinations=COMBINATIONS)
    destination = args.output_dir / 'config.json'
    if args.output_dir.exists() and not destination.is_file():
        parser.error('Output directory exists without config.json; choose a new directory')
    if destination.is_file() and json.loads(destination.read_text()) != configuration:
        parser.error('Resume config/code/input/dependencies differ; use the original settings or a new output directory')
    if not destination.exists():
        atomic_json(configuration, destination)
    print(f'{len(items)} inputs x {len(args.seeds)} seeds x {len(args.sample_fracs)} fractions x 7 fitted feature subsets', flush=True)
    payloads = [(args, split_config, item) for item in items]
    records = []
    if args.n_jobs == 1:
        for payload in payloads:
            records.extend(run_input(payload))
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
            for result in pool.map(run_input, payloads):
                records.extend(result)
    summary = pd.DataFrame(records)
    atomic_csv(summary, args.output_dir / 'evaluation_summary.csv')
    summarize(summary, args.output_dir, args.precision_ks)
    print(f'Saved {len(summary)} metric records to {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
