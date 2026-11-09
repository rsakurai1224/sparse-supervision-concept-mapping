#!/usr/bin/env python3
"""Audit completed feature ablation and write descriptive tables and figures."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ORDER = ['raw_pi', 'pi', 'C', 'M', 'C+M', 'pi+C', 'pi+M', 'pi+C+M']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=BASE / 'feature_ablation/openai')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    out = (args.output_dir or root / 'report').resolve()
    config = json.loads((root / 'config.json').read_text())
    s = pd.read_csv(root / 'evaluation_summary.csv')
    identity = ['input_file', 'seed', 'sample_frac', 'model', 'stage']
    assert not s.duplicated(identity).any(), 'Duplicate result rows'
    inputs = {v['path'] for v in config['inputs']}
    assert set(s.input_file) == inputs
    expected = len(inputs) * len(config['seeds']) * len(config['sample_fracs'])
    assert set(s.seed) == set(config['seeds'])
    assert set(s.sample_frac) == set(config['sample_fracs'])
    counts = s.groupby(['model', 'stage']).size()
    assert len(counts) == 15 and counts.eq(expected).all(), 'Incomplete model/seed/fraction grid'
    assert s[['roc_auc', 'ap', 'precision_at_10']].notna().all().all()
    checkpoints = list(root.glob('alpha*/feat*/seed*/frac*/checkpoint.json'))
    assert len(checkpoints) == expected
    for checkpoint in checkpoints:
        info = json.loads(checkpoint.read_text())
        assert info['status'] == 'completed'
        assert sha(checkpoint.parent / 'metrics.csv') == info['files']['metrics.csv'], checkpoint
    metrics = ['roc_auc', 'ap', 'precision_at_10', 'precision_at_50', 'precision_at_100',
               'brier', 'log_loss', 'f1_top_prevalence']
    keys = ['input_file', 'pattern', 'truepairs', 'sample_frac', 'model', 'stage']
    averaged = s.groupby(keys)[metrics].mean().reset_index()
    stored = pd.read_csv(root / 'seed_averaged_metrics.csv')
    left = averaged.set_index(keys).sort_index()
    right = stored.set_index(keys).sort_index()
    assert left.index.equals(right.index)
    assert np.allclose(left[metrics], right[metrics], equal_nan=True, atol=1e-12)
    out.mkdir(parents=True, exist_ok=True)
    chosen = averaged[(averaged.stage == 'calibrated') | (averaged.model == 'raw_pi')]
    overall = chosen.groupby(['sample_frac', 'model'])[metrics].mean()
    overall.to_csv(out / 'overall_selected_stage.csv')
    overlap = chosen.groupby(['sample_frac', 'truepairs', 'model'])[metrics].mean()
    overlap.to_csv(out / 'by_overlap.csv')
    pair = pd.read_csv(root / 'paired_vs_raw_pi.csv')
    pair = pair[pair.stage == 'calibrated'].copy()
    pair['alpha'] = pair.pattern.str.extract(r'alpha([\d.]+)').astype(float)
    pair['epsilon'] = pair.pattern.str.extract(r'eps([\deE+.-]+)').astype(float)
    delta_metrics = ['delta_roc_auc', 'delta_ap', 'delta_precision_at_10', 'delta_precision_at_100']
    pair.groupby(['sample_frac', 'model', 'epsilon'])[delta_metrics].mean().to_csv(out / 'deltas_vs_raw_pi_by_epsilon.csv')
    pair.groupby(['sample_frac', 'model', 'alpha'])[delta_metrics].mean().to_csv(out / 'deltas_vs_raw_pi_by_alpha.csv')
    wins = []
    for (fraction, model), group in pair.groupby(['sample_frac', 'model']):
        for metric in ['roc_auc', 'ap', 'precision_at_10', 'precision_at_100']:
            d = group['delta_' + metric]
            wins.append(dict(sample_frac=fraction, model=model, metric=metric,
                mean_delta=d.mean(), improved=int((d > 1e-10).sum()),
                unchanged=int((d.abs() <= 1e-10).sum()), worsened=int((d < -1e-10).sum())))
    pd.DataFrame(wins).to_csv(out / 'paired_win_loss_counts.csv', index=False)
    cal = averaged[averaged.model != 'raw_pi'].pivot(
        index=['input_file', 'sample_frac', 'model'], columns='stage', values=['brier', 'log_loss'])
    rows = []
    for (fraction, model), g in cal.groupby(level=['sample_frac', 'model']):
        for metric in ['brier', 'log_loss']:
            raw, corrected = g[(metric, 'raw')], g[(metric, 'calibrated')]
            rows.append(dict(sample_frac=fraction, model=model, metric=metric,
                raw_mean=raw.mean(), calibrated_mean=corrected.mean(),
                relative_reduction=1 - corrected.mean() / raw.mean(),
                improved_conditions=int((corrected < raw - 1e-10).sum()),
                worsened_conditions=int((corrected > raw + 1e-10).sum())))
    pd.DataFrame(rows).to_csv(out / 'calibration_summary.csv', index=False)
    plot_results(overall, cal, out)
    audit = dict(inputs=len(inputs), expected_checkpoints=expected,
        verified_metric_checkpoints=len(checkpoints), result_rows=len(s),
        sample_fracs=config['sample_fracs'], seeds=config['seeds'],
        training_sizes=sorted(s.n_train.unique().tolist()),
        evaluation_sizes=sorted(s.n_eval.unique().tolist()),
        config_sha256=sha(root / 'config.json'), summary_sha256=sha(root / 'evaluation_summary.csv'),
        seed_average_reproduced=True, metrics_checkpoint_hashes_verified=True,
        full_prediction_hashes_verified=False, dependency_versions=config['versions'],
        interpretation='Descriptive, equal weighting after seed averaging; no independent replicate or significance claim.')
    (out / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(overall.round(6).to_string())
    print(f'Audit passed; tables and figures saved to {out}')


def plot_results(overall, calibration, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for fraction in overall.index.get_level_values('sample_frac').unique():
        table = overall.xs(fraction).reindex(ORDER)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, metric in zip(axes.flat, ['roc_auc', 'ap', 'precision_at_10', 'brier']):
            values = table[metric]
            ax.bar(range(len(ORDER)), values, color=['gray', '#4C78A8', '#BAB0AC', '#BAB0AC', '#BAB0AC', '#F58518', '#54A24B', '#B279A2'])
            ax.set_xticks(range(len(ORDER)), ORDER, rotation=35, ha='right')
            ax.set_ylabel(metric + (' (lower is better)' if metric == 'brier' else ' (higher is better)'))
            ax.grid(axis='y', alpha=.2)
        fig.suptitle(f'Feature ablation, training fraction={fraction:g}; calibrated models and raw pi\nMeans across conditions after averaging seeds')
        fig.tight_layout()
        fig.savefig(out / f'feature_tradeoffs_frac{fraction:g}.png', dpi=200)
        fig.savefig(out / f'feature_tradeoffs_frac{fraction:g}.pdf')
        plt.close(fig)
        group = calibration.xs(fraction, level='sample_frac')
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        order = [m for m in ORDER if m != 'raw_pi']
        for ax, metric in zip(axes, ['brier', 'log_loss']):
            raw = group[(metric, 'raw')].groupby('model').mean().reindex(order)
            corrected = group[(metric, 'calibrated')].groupby('model').mean().reindex(order)
            locations = np.arange(len(order))
            ax.bar(locations - .18, raw, width=.36, label='Before correction')
            ax.bar(locations + .18, corrected, width=.36, label='After correction')
            ax.set_xticks(locations, order, rotation=35, ha='right')
            ax.set_ylabel(metric + ' (lower is better)')
            ax.grid(axis='y', alpha=.2)
        axes[-1].legend(fontsize=8)
        fig.suptitle(f'Prevalence correction, training fraction={fraction:g}; same fitted models/evaluation rows')
        fig.tight_layout()
        fig.savefig(out / f'prevalence_correction_frac{fraction:g}.png', dpi=200)
        fig.savefig(out / f'prevalence_correction_frac{fraction:g}.pdf')
        plt.close(fig)


if __name__ == '__main__':
    main()
