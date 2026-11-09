#!/usr/bin/env python3
"""Audit nonlinear comparison outputs and export descriptive report source data."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=BASE / 'nonlinear_comparison/openai/pi+C+M/hgb+logistic+mlp')
    args = parser.parse_args()
    root = args.input_dir.resolve()
    out = root / 'report'
    config = json.loads((root / 'config.json').read_text())
    s = pd.read_csv(root / 'evaluation_summary.csv')
    n = len(config['inputs']) * len(config['seeds']) * len(config['sample_fracs'])
    assert set(s.input_file) == {v['path'] for v in config['inputs']}
    assert not s.duplicated(['input_file', 'seed', 'sample_frac', 'learner', 'stage']).any()
    assert len(s) == n * (1 + 2 * len(config['models']))
    assert s.groupby(['learner', 'stage']).size().eq(n).all()
    assert s[['roc_auc', 'ap', 'precision_at_10']].notna().all().all()
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = list(root.glob('alpha*/feat*/seed*/frac*/*/checkpoint.json'))
    assert len(checkpoints) == n * len(config['models'])
    diagnostics = []
    for checkpoint in checkpoints:
        info = json.loads(checkpoint.read_text())
        assert sha(checkpoint.parent / 'metrics.csv') == info['files']['metrics.csv']
        assert sha(checkpoint.parent / 'model_info.json') == info['files']['model_info.json']
        model = json.loads((checkpoint.parent / 'model_info.json').read_text())
        rel = checkpoint.relative_to(root).parts
        iterations = np.asarray(model.get('n_iter', 0)).reshape(-1)
        diagnostics.append(dict(pattern=rel[0], input_stem=rel[1], seed=int(rel[2][4:]),
            sample_frac=float(rel[3][4:]), learner=rel[4], iterations=int(iterations.max()),
            convergence_warning_count=model['convergence_warning_count'],
            selected_mlp_at_iteration_limit=(rel[4] == 'mlp' and iterations.max() >= config['mlp_max_iter']),
            best_params=json.dumps(model['best_params'], sort_keys=True)))
    diagnostics = pd.DataFrame(diagnostics)
    diagnostics.to_csv(out / 'fit_diagnostics.csv', index=False)
    keys = ['input_file', 'pattern', 'truepairs', 'feature_set', 'sample_frac', 'learner', 'stage']
    metrics = ['brier', 'log_loss', 'roc_auc', 'ap', 'precision_at_10', 'precision_at_100']
    averaged = s.groupby(keys)[metrics].mean().reset_index()
    stored = pd.read_csv(root / 'seed_averaged_metrics.csv').set_index(keys).sort_index()
    recalculated = averaged.set_index(keys).sort_index()
    assert recalculated.index.equals(stored.index)
    assert np.allclose(recalculated[metrics], stored[metrics], equal_nan=True, atol=1e-12)
    chosen = averaged[(averaged.stage == 'calibrated') | (averaged.learner == 'raw_pi')]
    chosen.groupby(['sample_frac', 'learner'])[metrics].mean().to_csv(out / 'overall_selected_stage.csv')
    chosen.groupby(['sample_frac', 'truepairs', 'learner'])[metrics].mean().to_csv(out / 'by_overlap.csv')
    paired = pd.read_csv(root / 'paired_vs_logistic.csv')
    paired = paired[paired.stage == 'calibrated'].copy()
    wins = []
    for learner, group in paired.groupby('learner'):
        for metric in ['brier', 'log_loss']:
            d = group['delta_' + metric]
            wins.append(dict(learner=learner, metric=metric, mean_delta=d.mean(),
                improved=int((d < -1e-10).sum()), worsened=int((d > 1e-10).sum())))
    pd.DataFrame(wins).to_csv(out / 'paired_vs_logistic_summary.csv', index=False)
    paired['alpha'] = paired.pattern.str.extract(r'alpha([\d.]+)').astype(float)
    paired['epsilon'] = paired.pattern.str.extract(r'eps([\deE+.-]+)').astype(float)
    for parameter in ['alpha', 'epsilon']:
        paired.groupby(['learner', parameter])[['delta_brier', 'delta_log_loss']].mean().to_csv(out / f'deltas_by_{parameter}.csv')
    calibrated = averaged[averaged.learner != 'raw_pi'].pivot(
        index=['input_file', 'sample_frac', 'learner'], columns='stage', values=['brier', 'log_loss'])
    correction = []
    for (fraction, learner), group in calibrated.groupby(level=['sample_frac', 'learner']):
        for metric in ['brier', 'log_loss']:
            raw, cal = group[(metric, 'raw')], group[(metric, 'calibrated')]
            correction.append(dict(sample_frac=fraction, learner=learner, metric=metric,
                raw_mean=raw.mean(), calibrated_mean=cal.mean(),
                relative_reduction=1 - cal.mean() / raw.mean(),
                improved_conditions=int((cal < raw - 1e-10).sum())))
    pd.DataFrame(correction).to_csv(out / 'prevalence_correction.csv', index=False)
    bad = diagnostics[diagnostics.selected_mlp_at_iteration_limit]
    bad.to_csv(out / 'selected_mlp_iteration_limit.csv', index=False)
    bad_conditions = set(zip(bad.pattern, bad.input_stem))
    keep = ~chosen.apply(lambda row: (row.pattern, Path(row.input_file).stem) in bad_conditions, axis=1)
    chosen[keep].groupby('learner')[metrics].mean().to_csv(out / 'sensitivity_exclude_iteration_limit_conditions.csv')
    plots(chosen, calibrated, out)
    audit = dict(inputs=len(config['inputs']), seeds=config['seeds'], features=config['features'],
        sample_fracs=config['sample_fracs'], records=len(s),
        verified_checkpoints=len(checkpoints), seed_averages_reproduced=True,
        metric_and_model_info_hashes_verified=True, prediction_hashes_verified=False,
        convergence_warning_count=int(diagnostics.convergence_warning_count.sum()),
        selected_mlp_at_iteration_limit=len(bad), excluded_conditions_in_sensitivity=len(bad_conditions),
        config_sha256=sha(root / 'config.json'), summary_sha256=sha(root / 'evaluation_summary.csv'))
    (out / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))
    print('Saved report data/figures:', out)


def plots(chosen, calibrated, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for fraction, subset in chosen[chosen.learner != 'raw_pi'].groupby('sample_frac'):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, metric in zip(axes, ['brier', 'log_loss']):
            for learner, data in subset.groupby('learner'):
                values = data.groupby('truepairs')[metric].mean()
                x = [float(v.removeprefix('truepairs').replace('_', '.')) * 100 for v in values.index]
                ax.plot(x, values, marker='o', label=learner)
            ax.set(xlabel='Shared-record fraction (%)', ylabel=metric + ' (lower is better)')
            ax.grid(alpha=.2)
        axes[-1].legend()
        fig.suptitle('pi+C+M, prevalence-corrected; means over settings after averaging five training seeds')
        fig.tight_layout()
        for suffix in ['png', 'pdf']:
            fig.savefig(out / f'probability_quality_by_overlap_frac{fraction:g}.{suffix}', dpi=200)
        plt.close(fig)
        group = calibrated.xs(fraction, level='sample_frac')
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, metric in zip(axes, ['brier', 'log_loss']):
            order = ['logistic', 'hgb', 'mlp']
            raw = group[(metric, 'raw')].groupby('learner').mean().reindex(order)
            cal = group[(metric, 'calibrated')].groupby('learner').mean().reindex(order)
            x = np.arange(3)
            ax.bar(x - .18, raw, .36, label='Before correction')
            ax.bar(x + .18, cal, .36, label='After correction')
            ax.set_xticks(x, order)
            ax.set_ylabel(metric + ' (lower is better)')
            ax.grid(axis='y', alpha=.2)
        axes[-1].legend(fontsize=8)
        fig.suptitle('Same fitted models and evaluation rows; pi+C+M')
        fig.tight_layout()
        for suffix in ['png', 'pdf']:
            fig.savefig(out / f'prevalence_correction_frac{fraction:g}.{suffix}', dpi=200)
        plt.close(fig)


if __name__ == '__main__':
    main()
