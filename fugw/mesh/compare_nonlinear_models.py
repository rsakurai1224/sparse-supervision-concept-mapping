#!/usr/bin/env python3
"""Compare small MLP, histogram gradient boosting, logistic regression and raw pi.

Select a feature subset explicitly after the separate feature-ablation experiment.
Reuses its fixed evaluation split; never updates the running ablation outputs.
"""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import inspect
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neural_network import MLPClassifier

from compare_feature_combinations import (FEATURES, atomic_csv, atomic_json, calibrate,
                                          digest, score_metrics)
from compare_sample_fractions import make_split

BASE = Path(__file__).resolve().parent


class WeightedMLPClassifier(ClassifierMixin, BaseEstimator):
    """Compute balanced weights inside each CV training fold (sklearn >=1.7)."""

    def __init__(self, hidden_layer_sizes=(8,), alpha=.1, max_iter=1000,
                 random_state=2026, class_weight='balanced'):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state
        self.class_weight = class_weight

    def fit(self, X, y):
        from sklearn.utils.class_weight import compute_sample_weight
        self.estimator_ = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha, solver='lbfgs', max_iter=self.max_iter,
            random_state=self.random_state, early_stopping=False)
        kwargs = {}
        if self.class_weight is not None:
            kwargs['sample_weight'] = compute_sample_weight(self.class_weight, y)
        self.estimator_.fit(X, y, **kwargs)
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = self.estimator_.n_features_in_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


def parse_features(tokens):
    aliases = {'pi': 'pi', 'pi_score': 'pi', 'c': 'C', 'c_source': 'C',
               'm': 'M', 'm_source': 'M'}
    selected = set()
    for token in tokens:
        for value in token.replace(',', '+').split('+'):
            if value.lower() not in aliases:
                raise ValueError(f'Unknown feature: {value}. Use pi, C, M.')
            selected.add(aliases[value.lower()])
    if not selected:
        raise ValueError('Select at least one feature')
    return [key for key in FEATURES if key in selected]


def fit_model(learner, train, evaluation, y, columns, folds, args):
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GridSearchCV
    from sklearn.exceptions import ConvergenceWarning
    if learner == 'logistic':
        estimator = LogisticRegression(penalty='l2', solver='lbfgs', max_iter=10000,
            class_weight=args.class_weight, random_state=args.model_seed)
        grid = {'classifier__C': args.cs}
    elif learner == 'hgb':
        estimator = HistGradientBoostingClassifier(learning_rate=.05,
            max_iter=args.hgb_iterations, min_samples_leaf=args.hgb_min_samples_leaf,
            early_stopping=False, class_weight=args.class_weight, random_state=args.model_seed)
        grid = {'classifier__max_leaf_nodes': args.hgb_leaf_nodes,
                'classifier__l2_regularization': args.hgb_l2}
    else:
        estimator = WeightedMLPClassifier(max_iter=args.mlp_max_iter,
            class_weight=args.class_weight, random_state=args.model_seed)
        grid = {'classifier__hidden_layer_sizes': [(width,) for width in args.mlp_widths],
                'classifier__alpha': args.mlp_alphas}
    pipeline = Pipeline([('imputer', SimpleImputer(strategy='median')),
                         ('scaler', StandardScaler()), ('classifier', estimator)])
    search = GridSearchCV(pipeline, grid, cv=folds, scoring='neg_log_loss',
                          n_jobs=1, refit=True, error_score='raise')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        search.fit(train[columns], y)
    convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    other_warnings = [str(w.message) for w in caught if not issubclass(w.category, ConvergenceWarning)]
    fitted = search.best_estimator_.named_steps['classifier']
    inner = fitted.estimator_ if learner == 'mlp' else fitted
    info = dict(learner=learner, features=columns, best_params=search.best_params_,
                cv_neg_log_loss=float(search.best_score_),
                convergence_warning_count=len(convergence),
                convergence_warnings=sorted(set(convergence)), other_warnings=sorted(set(other_warnings)))
    if hasattr(inner, 'n_iter_'):
        info['n_iter'] = np.asarray(inner.n_iter_).tolist()
    scaler = search.best_estimator_.named_steps['scaler']
    info.update(scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist())
    return search.predict_proba(evaluation[columns])[:, 1], info


def cached_records(folder, identity):
    try:
        checkpoint = json.loads((folder / 'checkpoint.json').read_text())
        if checkpoint['identity'] != identity:
            return None
        for name, checksum in checkpoint['files'].items():
            if digest(folder / name) != checksum:
                return None
        frame = pd.read_csv(folder / 'metrics.csv')
        if set(frame.stage) != {'raw', 'calibrated'} or len(frame) != 2:
            return None
        return frame.to_dict('records')
    except (OSError, KeyError, ValueError, pd.errors.ParserError):
        return None


def run_input(payload):
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits
    args, split_config, item = payload
    path = Path(item['path'])
    if digest(path) != item['sha256']:
        raise ValueError(f'Input changed: {path}')
    frame = pd.read_csv(path)
    columns = [FEATURES[key] for key in args.features]
    if 'index' in frame or not {'source_label', 'target_label', 'pi_score', *columns} <= set(frame):
        raise ValueError(f'Invalid input columns: {path}')
    if frame[['source_label', 'target_label']].isna().any().any():
        raise ValueError(f'Missing truth identifiers: {path}')
    if not np.isfinite(frame[list(set(columns + ['pi_score']))].to_numpy(dtype=float)).all():
        raise ValueError(f'Nonfinite selected features: {path}')
    frame.insert(0, 'index', np.arange(len(frame)))
    eval_ids, training = make_split(len(frame), split_config['eval_frac'],
                                    split_config['eval_seed'], args.seeds, args.sample_fracs)
    saved = args.experiment_dir / path.parent.name / path.stem
    if not np.array_equal(eval_ids, pd.read_csv(saved / 'evaluation_indices.csv')['index']):
        raise ValueError(f'Fixed evaluation indices differ: {saved}')
    evaluation = frame.iloc[eval_ids].copy()
    pd.testing.assert_frame_equal(evaluation.reset_index(drop=True),
        pd.read_csv(saved / 'evaluation_labels.csv'), check_dtype=False,
        check_exact=False, rtol=1e-12, atol=1e-15)
    truth = (evaluation.source_label == evaluation.target_label).to_numpy(dtype=int)
    output = args.output_dir / path.parent.name / path.stem
    atomic_csv(evaluation[['index']], output / 'evaluation_indices.csv')
    records = []
    for (seed, fraction), train_ids in training.items():
        train = frame.iloc[train_ids]
        y = (train.source_label == train.target_label).to_numpy(dtype=int)
        if np.bincount(y, minlength=2).min() < args.cv_folds:
            raise ValueError(f'Insufficient training class counts: {path}, {seed}, {fraction}')
        prevalence = float(y.mean())
        folds = list(StratifiedKFold(n_splits=args.cv_folds, shuffle=True,
                     random_state=args.cv_seed).split(train, y))
        common = dict(input_file=str(path), pattern=path.parent.name, truepairs=item['truepairs'],
            feature_set='+'.join(args.features), seed=seed, sample_frac=fraction,
            n_train=len(train_ids), train_positive_rate=prevalence)
        baseline = dict(common, learner='raw_pi', stage='score', intercept_shift=np.nan,
                        convergence_warning_count=0)
        baseline.update(score_metrics(truth, evaluation.pi_score, prevalence,
                                      args.precision_ks, tie_seed=args.cv_seed))
        records.append(baseline)
        condition_root = output / f'seed{seed}' / f'frac{fraction:g}'
        atomic_csv(pd.DataFrame({'index': train_ids}), condition_root / 'training_indices.csv')
        for learner in args.models:
            folder = condition_root / learner
            identity = dict(input_sha256=item['sha256'], seed=seed, sample_frac=fraction,
                            learner=learner, features=args.features)
            cached = cached_records(folder, identity)
            if cached is not None:
                records.extend(cached)
                continue
            with threadpool_limits(limits=1):
                raw, info = fit_model(learner, train, evaluation, y, columns, folds, args)
            corrected, shift = calibrate(raw, prevalence)
            condition = []
            predictions = evaluation[['index']].copy()
            predictions['truth'] = truth
            predictions['raw_pi'] = evaluation.pi_score.to_numpy()
            for stage, values in [('raw', raw), ('calibrated', corrected)]:
                predictions[f'{stage}_probability'] = values
                record = dict(common, learner=learner, stage=stage, intercept_shift=shift,
                              convergence_warning_count=info['convergence_warning_count'])
                record.update(score_metrics(truth, values, prevalence, args.precision_ks,
                                            probability=True, tie_seed=args.cv_seed))
                condition.append(record)
            info['intercept_shift'] = shift
            atomic_csv(predictions, folder / 'predictions.csv')
            atomic_csv(pd.DataFrame(condition), folder / 'metrics.csv')
            atomic_json(info, folder / 'model_info.json')
            atomic_json({'identity': identity, 'files': {name: digest(folder / name)
                for name in ['predictions.csv', 'metrics.csv', 'model_info.json']}}, folder / 'checkpoint.json')
            records.extend(condition)
    print(f'Completed/resumed {path.parent.name}/{path.stem}', flush=True)
    return records


def summarize(summary, output, ks):
    metrics = ['roc_auc', 'ap', 'ap_lift', *[f'precision_at_{k}' for k in ks],
        'brier', 'log_loss', 'calibration_bias', 'accuracy_at_half',
        'accuracy_top_prevalence', 'precision_top_prevalence',
        'recall_top_prevalence', 'f1_top_prevalence']
    keys = ['input_file', 'pattern', 'truepairs', 'feature_set', 'sample_frac']
    averaged = summary.groupby(keys + ['learner', 'stage'])[metrics].mean().reset_index()
    atomic_csv(averaged, output / 'seed_averaged_metrics.csv')
    for groups, name in [(['truepairs', 'sample_frac', 'feature_set', 'learner', 'stage'], 'comparison_stats'),
                          (['sample_frac', 'feature_set', 'learner', 'stage'], 'overall_stats')]:
        averaged.groupby(groups)[metrics].agg(['mean', 'std', 'count']).to_csv(output / f'{name}.csv')
    base = averaged[averaged.learner == 'raw_pi'][keys + metrics]
    paired = averaged[averaged.learner != 'raw_pi'].merge(base, on=keys,
        suffixes=('', '_baseline'), validate='many_to_one')
    for metric in metrics:
        paired[f'delta_{metric}'] = paired[metric] - paired[f'{metric}_baseline']
    atomic_csv(paired, output / 'paired_vs_raw_pi.csv')
    if (averaged.learner == 'logistic').any():
        base = averaged[averaged.learner == 'logistic'][keys + ['stage'] + metrics]
        paired = averaged[averaged.learner.isin(['hgb', 'mlp'])].merge(base,
            on=keys + ['stage'], suffixes=('', '_baseline'), validate='many_to_one')
        for metric in metrics:
            paired[f'delta_{metric}'] = paired[metric] - paired[f'{metric}_baseline']
        atomic_csv(paired, output / 'paired_vs_logistic.csv')
    stages = summary[summary.learner != 'raw_pi'].pivot(index=keys + ['seed', 'learner'],
        columns='stage', values=metrics)
    differences = pd.DataFrame({f'delta_{m}': stages[(m, 'calibrated')] - stages[(m, 'raw')] for m in metrics})
    atomic_csv(differences.reset_index(), output / 'calibration_paired_differences.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    shown = averaged[(averaged.stage == 'calibrated') | (averaged.learner == 'raw_pi')]
    for fraction, subset in shown.groupby('sample_frac'):
        order = ['raw_pi'] + [m for m in ['logistic', 'hgb', 'mlp'] if m in set(subset.learner)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, metric in zip(axes, ['roc_auc', 'ap']):
            for overlap, data in subset.groupby('truepairs'):
                values = data.groupby('learner')[metric].mean().reindex(order)
                ax.plot(range(len(order)), values, marker='o', label=overlap)
            ax.set_xticks(range(len(order)), order)
            ax.set(ylabel=metric, ylim=(0, 1))
            ax.grid(alpha=.2)
        axes[-1].legend(fontsize=8)
        fig.suptitle(f"Features={subset.feature_set.iloc[0]}, labelled fraction={fraction:g}; mean over settings after seeds")
        fig.tight_layout()
        fig.savefig(output / f'model_comparison_frac{fraction:g}.png', dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', nargs='+', required=True, help='Selected subset: pi C M, pi+C, or column names')
    parser.add_argument('--models', choices=['logistic', 'hgb', 'mlp'], nargs='+', default=['logistic', 'hgb', 'mlp'])
    parser.add_argument('--experiment-dir', type=Path, default=BASE / 'sample_frac_experiments/openai')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--sample-fracs', type=float, nargs='+', default=[.05])
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--precision-ks', type=int, nargs='+', default=[10, 50, 100])
    parser.add_argument('--cv-folds', type=int, default=5)
    parser.add_argument('--cv-seed', type=int, default=2026)
    parser.add_argument('--model-seed', type=int, default=2026)
    parser.add_argument('--class-weight', choices=['balanced', 'none'], default='balanced')
    parser.add_argument('--cs', type=float, nargs='+', default=np.logspace(-4, 4, 10).tolist())
    parser.add_argument('--hgb-leaf-nodes', type=int, nargs='+', default=[3, 7])
    parser.add_argument('--hgb-l2', type=float, nargs='+', default=[0, 1, 10])
    parser.add_argument('--hgb-iterations', type=int, default=200)
    parser.add_argument('--hgb-min-samples-leaf', type=int, default=20)
    parser.add_argument('--mlp-widths', type=int, nargs='+', default=[8, 16])
    parser.add_argument('--mlp-alphas', type=float, nargs='+', default=[.01, .1, 1])
    parser.add_argument('--mlp-max-iter', type=int, default=1000)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--max-inputs', type=int)
    parser.add_argument('--input-glob', default='alpha*_rho*_eps*/feat_source_truepairs*_to_feat_target_truepairs*.csv')
    args = parser.parse_args()
    try:
        args.features = parse_features(args.features)
    except ValueError as exc:
        parser.error(str(exc))
    args.models = sorted(set(args.models))
    args.class_weight = None if args.class_weight == 'none' else args.class_weight
    if ('mlp' in args.models and args.class_weight is not None
            and 'sample_weight' not in inspect.signature(MLPClassifier.fit).parameters):
        parser.error('Balanced MLP requires scikit-learn >=1.7; use a compatible Python or --class-weight none for all learners.')
    if min(args.n_jobs, args.hgb_iterations, args.hgb_min_samples_leaf, args.mlp_max_iter) < 1 or args.cv_folds < 2:
        parser.error('Require positive worker/iteration/leaf counts and cv-folds >=2')
    if min(args.cv_seed, args.model_seed) < 0 or min(args.precision_ks) < 1:
        parser.error('Seeds must be nonnegative and K positive')
    if min(args.hgb_leaf_nodes) < 2 or min(args.mlp_widths) < 1:
        parser.error('HGB leaf counts must be >=2 and MLP widths >=1')
    if any(not np.isfinite(v) or v <= 0 for v in args.cs):
        parser.error('Regularization C candidates must be finite and positive')
    if any(not np.isfinite(v) or v < 0 for v in args.hgb_l2 + args.mlp_alphas):
        parser.error('Regularization candidates must be finite and nonnegative')
    if args.max_inputs is not None and args.max_inputs < 1:
        parser.error('--max-inputs must be positive')
    args.experiment_dir = args.experiment_dir.resolve()
    config_path = args.experiment_dir / 'config.json'
    if not config_path.is_file():
        parser.error(f'Missing fixed-split config: {config_path}')
    split_config = json.loads(config_path.read_text())
    root = Path(split_config['root_dir']).resolve()
    args.seeds = sorted(set(split_config['seeds'] if args.seeds is None else args.seeds))
    args.sample_fracs = sorted(set(args.sample_fracs))
    args.precision_ks = sorted(set(args.precision_ks))
    if not set(args.seeds) <= set(split_config['seeds']) or not set(args.sample_fracs) <= set(split_config['sample_fracs']):
        parser.error('Choose seeds/fractions present in the existing split config')
    args.output_dir = (args.output_dir or BASE / 'nonlinear_comparison' /
                       args.experiment_dir.name / '+'.join(args.features) /
                       '+'.join(args.models)).resolve()
    # Prevent accidental reuse of active feature-ablation or source directories.
    protected = [root, args.experiment_dir, BASE / 'feature_ablation']
    if any(args.output_dir == p or p in args.output_dir.parents for p in protected):
        parser.error('Use a separate nonlinear-comparison output directory')
    existing = pd.read_csv(args.experiment_dir / 'evaluation_summary.csv')
    ratios = set(existing.truepairs)
    paths = [p for p in sorted(root.glob(args.input_glob))
             if any(p.name == f'feat_source_{r}_to_feat_target_{r}.csv' for r in ratios)]
    if args.max_inputs is not None:
        paths = paths[:args.max_inputs]
    if not paths:
        parser.error('No matching FUGW input CSVs')
    items = [dict(path=str(p.resolve()), sha256=digest(p),
                  truepairs=next(r for r in ratios if p.name == f'feat_source_{r}_to_feat_target_{r}.csv')) for p in paths]
    import sklearn
    import scipy
    import matplotlib
    manifest = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'n_jobs'}
    manifest.update(inputs=items, split_config=split_config, script_sha256=digest(__file__),
        shared_code_sha256=digest(BASE / 'compare_feature_combinations.py'),
        split_code_sha256=digest(BASE / 'compare_sample_fractions.py'),
        versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__))
    destination = args.output_dir / 'config.json'
    if args.output_dir.exists() and not destination.is_file():
        parser.error('Output exists without config.json; choose a new directory')
    if destination.is_file() and json.loads(destination.read_text()) != manifest:
        parser.error('Resume config/code/input/dependencies differ; choose a new directory')
    if not destination.exists():
        atomic_json(manifest, destination)
    print(f'{len(items)} inputs x {len(args.seeds)} seeds x {len(args.sample_fracs)} fractions; '
          f"features={'+'.join(args.features)}; models={','.join(args.models)}", flush=True)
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
    warnings_count = int(summary.convergence_warning_count.sum() // 2)
    print(f'Saved {len(summary)} metric records to {args.output_dir}; '
          f'{warnings_count} convergence warnings (details in model_info.json)', flush=True)


if __name__ == '__main__':
    main()
