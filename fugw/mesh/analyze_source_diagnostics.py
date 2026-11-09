#!/usr/bin/env python3
"""Label-stratified C/M diagnostics on the existing fixed MeSH evaluation sets.

No models are trained and no score direction is selected using evaluation labels.
AUC/AP use lower C/M and higher pi as prespecified correctness scores.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / 'source_diagnostics'


def ranking_metrics(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if not n1 or not n0:
        return np.nan, np.nan
    ranks = pd.Series(score).rank(method='average').to_numpy()
    auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    grouped = pd.DataFrame({'y': y, 'score': score}).groupby('score').y.agg(['sum', 'count']).sort_index(ascending=False)
    ap = ((grouped['sum'] / n1) * (grouped['sum'].cumsum() / grouped['count'].cumsum())).sum()
    return float(auc), float(ap)


def main():
    OUT.mkdir(exist_ok=True)
    summary = pd.read_csv(BASE / 'sample_frac_experiments/openai/evaluation_summary.csv')
    inputs = summary[['input_file', 'truepairs', 'label_file']].drop_duplicates()
    assert len(inputs) == 320
    records, quantiles, examples = [], [], []
    for row in inputs.itertuples(index=False):
        path = Path(row.input_file)
        frame = pd.read_csv(row.label_file)
        y = (frame.source_label == frame.target_label).to_numpy(dtype=int)
        assert len(frame) == 3096 and len(np.unique(y)) == 2
        import re
        match = re.fullmatch(r'alpha([\d.]+)_rho([\d.]+)_eps([\deE+.-]+)', path.parent.name)
        alpha, rho, epsilon = map(float, match.groups())
        common = dict(pattern=path.parent.name, truepairs=row.truepairs,
                      alpha=alpha, rho=rho, epsilon=epsilon, n=len(frame), positive_rate=float(y.mean()))
        for feature in ['c_source', 'm_source', 'pi_score']:
            values = frame[feature].to_numpy(dtype=float)
            assert np.isfinite(values).all()
            score = values if feature == 'pi_score' else -values
            auc, ap = ranking_metrics(y, score)
            rho_y = (pd.Series(values).corr(pd.Series(y), method='spearman')
                     if np.unique(values).size > 1 else np.nan)
            record = dict(common, feature=feature, auc=auc, ap=ap, ap_lift=ap / y.mean(),
                          unique_values=len(np.unique(values)), zero_fraction=float((values == 0).mean()),
                          negative_fraction=float((values < 0).mean()), spearman_truth=rho_y,
                          spearman_pi=(frame[feature].corr(frame.pi_score, method='spearman')
                                       if np.unique(values).size > 1 and frame.pi_score.nunique() > 1 else np.nan))
            threshold = np.quantile(values, .75 if feature == 'pi_score' else .25)
            selected = values >= threshold if feature == 'pi_score' else values <= threshold
            record['selected_fraction'] = float(selected.mean())
            record['selected_positive_rate'] = float(y[selected].mean())
            records.append(record)
            for label in [0, 1]:
                v = values[y == label]
                qs = np.quantile(v, [0, .1, .25, .5, .75, .9, 1])
                quantiles.append(dict(common, feature=feature, correct=label, count=len(v),
                                      **dict(zip(['min', 'q10', 'q25', 'median', 'q75', 'q90', 'max'], qs))))
        if alpha == .5 and rho == 10 and epsilon == .001 and row.truepairs in ['truepairs0_2', 'truepairs1_0']:
            examples.append((row.truepairs, frame))
    results = pd.DataFrame(records)
    results.to_csv(OUT / 'single_feature_metrics.csv', index=False)
    pd.DataFrame(quantiles).to_csv(OUT / 'class_conditional_quantiles.csv', index=False)
    for dimensions, name in [(['feature', 'alpha'], 'by_alpha'),
                             (['feature', 'epsilon'], 'by_epsilon'),
                             (['feature', 'rho'], 'by_rho'),
                             (['feature', 'truepairs'], 'by_overlap'),
                             (['feature', 'alpha', 'epsilon'], 'by_alpha_epsilon')]:
        results.groupby(dimensions)[['auc', 'ap', 'ap_lift', 'selected_positive_rate', 'spearman_pi']].agg(['mean', 'std', 'min', 'max']).to_csv(OUT / f'{name}.csv')
    # Compare the raw transport ranking with the already fitted models on
    # exactly the same rows, averaging training seeds within each alignment.
    fitted = summary.groupby(['input_file', 'truepairs', 'sample_frac'])[['roc_auc', 'auprc']].mean().reset_index()
    fitted['pattern'] = fitted.input_file.map(lambda value: Path(value).parent.name)
    comparison = results.loc[results.feature == 'pi_score',
                             ['pattern', 'truepairs', 'auc', 'ap']].merge(
        fitted, on=['pattern', 'truepairs'], validate='one_to_many')
    comparison['auc_difference_model_minus_pi'] = comparison.roc_auc - comparison.auc
    comparison['ap_difference_model_minus_pi'] = comparison.auprc - comparison.ap
    comparison.to_csv(OUT / 'transport_vs_existing_models.csv', index=False)
    comparison.groupby('sample_frac')[['auc', 'roc_auc', 'ap', 'auprc',
                                      'auc_difference_model_minus_pi',
                                      'ap_difference_model_minus_pi']].mean().to_csv(
        OUT / 'transport_vs_existing_models_summary.csv')
    plot_diagnostics(results, examples)
    notes = {'rows_per_condition': 3096, 'alignments': 320,
             'source': 'sample_frac_experiments/openai/*/*/evaluation_labels.csv, indexed from the aggregate summary',
             'directions': {'c_source': 'lower predicts correct', 'm_source': 'lower predicts correct', 'pi_score': 'higher predicts correct'},
             'interpretation': 'Descriptive diagnostics on existing evaluation rows, not independent validation or a fitted ablation.',
             'quarter_selection': 'C/M <= within-condition 25th percentile; pi >= within-condition 75th percentile. Ties retained.',
             'units': 'Mean/SD summarize parameter conditions, not independent data replicates.'}
    (OUT / 'provenance.json').write_text(json.dumps(notes, indent=2) + '\n')
    print(results.groupby('feature').auc.agg(['mean', 'std', 'min', 'max']).to_string())
    print('AUC by alpha/epsilon:')
    print(results.groupby(['feature', 'alpha', 'epsilon']).auc.mean().unstack().round(4).to_string())
    print('AUC directions:', results.groupby('feature').auc.agg(above_chance=lambda v: (v > .5).sum(), below_chance=lambda v: (v < .5).sum(), constant=lambda v: (v == .5).sum()).to_string())


def plot_diagnostics(results, examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, feature in zip(axes, ['c_source', 'm_source', 'pi_score']):
        for alpha, group in results[results.feature == feature].groupby('alpha'):
            values = group.groupby('epsilon').auc.mean()
            ax.plot(values.index, values.values, marker='o', label=f'alpha={alpha:g}')
        ax.set(xscale='log', ylim=(0, 1), xlabel='epsilon', title=feature)
        ax.axhline(.5, color='grey', linestyle='--')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Single-feature ROC-AUC on fixed evaluation rows')
    axes[-1].legend(fontsize=8)
    fig.suptitle('Lower C/M and higher pi predict correctness; means over rho and overlap')
    fig.tight_layout()
    fig.savefig(OUT / 'single_feature_auc_by_alpha_epsilon.png', dpi=200)
    fig.savefig(OUT / 'single_feature_auc_by_alpha_epsilon.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for row, (overlap, frame) in enumerate(sorted(examples)):
        correct = (frame.source_label == frame.target_label).to_numpy()
        for col, feature in enumerate(['c_source', 'm_source']):
            ax = axes[row, col]
            values = frame[feature].to_numpy()
            positive = values[values > 0]
            floor = positive.min() / 10 if len(positive) else 1e-30
            logs = np.log10(np.maximum(values, floor))
            bins = np.linspace(logs.min(), logs.max(), 40)
            if bins[0] == bins[-1]:
                bins = np.linspace(logs[0] - 1, logs[0] + 1, 40)
            for label, name in [(False, 'incorrect'), (True, 'correct')]:
                ax.hist(logs[correct == label], bins=bins, density=True, histtype='step', linewidth=1.7, label=name)
            ax.set(xlabel=f'log10({feature})', ylabel='Class-normalized density', title=f'{overlap}; nonpositive={(values <= 0).sum()}')
            ax.legend()
    fig.suptitle('alpha=0.5, rho=10, epsilon=0.001; fixed evaluation rows')
    fig.tight_layout()
    fig.savefig(OUT / 'class_conditional_distributions.png', dpi=200)
    fig.savefig(OUT / 'class_conditional_distributions.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
