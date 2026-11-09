#!/usr/bin/env python3
"""Plot unfiltered candidate relations, equally weighting common FUGW settings."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / 'mesh_style_analysis' / 'report'
ORDER = ['BCmodernbertST', 'bgem3dense', 'clinicalbert', 'clinicalmodernbert',
         'modernbertST1', 'modernbertST2', 'openai', 'umlsbert']
RELATIONS = ['yes', 'related', 'no']

def main():
    inputs = pd.read_csv(BASE / 'mesh_style_analysis/nonlinear_comparison/evaluation_summary.csv',
                         usecols=['embedding', 'pattern', 'input_file']).drop_duplicates()
    inputs = inputs[inputs.embedding.ne('modernbert')]
    common = set.intersection(*(set(g.pattern) for _, g in inputs.groupby('embedding')))
    rows = []
    for item in inputs[inputs.pattern.isin(common)].itertuples(index=False):
        labels = pd.read_csv(item.input_file, usecols=['relation']).relation.fillna('').str.strip().str.lower()
        valid = labels.isin(RELATIONS)
        counts = labels[valid].value_counts()
        row = dict(embedding=item.embedding, pattern=item.pattern, n_raw=len(labels),
                   n_known=int(valid.sum()), n_excluded=int((~valid).sum()))
        for relation in RELATIONS:
            row[relation + '_count'] = int(counts.get(relation, 0))
            row[relation + '_fraction'] = row[relation + '_count'] / row['n_known']
        rows.append(row)
    detail = pd.DataFrame(rows)
    fractions = [r + '_fraction' for r in RELATIONS]
    means = detail.groupby('embedding')[fractions].mean().reindex(ORDER)
    assert np.allclose(means.sum(axis=1), 1)
    summary = means.copy()
    summary['n_conditions'] = detail.groupby('embedding').size()
    summary['excluded_total'] = detail.groupby('embedding').n_excluded.sum()
    OUT.mkdir(parents=True, exist_ok=True)
    detail.to_csv(OUT / 'candidate_composition_by_condition_common40.csv', index=False)
    summary.to_csv(OUT / 'candidate_composition_common40.csv')
    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    bottom = np.zeros(len(means))
    colors = ['#2A9D8F', '#E9C46A', '#D9695F']
    for relation, color in zip(RELATIONS, colors):
        values = means[relation + '_fraction'].to_numpy() * 100
        ax.bar(ORDER, values, bottom=bottom, label=relation, color=color, width=.72,
               edgecolor='white', linewidth=.6)
        for i, (b, v) in enumerate(zip(bottom, values)):
            if v >= 4:
                ax.text(i, b + v/2, f'{v:.1f}%', ha='center', va='center', fontsize=10)
        bottom += values
    ax.set_ylabel('Candidate composition (%)')
    ax.set_ylim(0, 100)
    ax.set_title('Informa–GWAS Catalog: all candidate pairs by embedding model\n'
                 f'Equal-weight mean across {len(common)} common FUGW settings', fontsize=13)
    ax.tick_params(axis='x', rotation=40)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment('right')
    ax.legend(title='LLM relation', loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(.01, .015, 'Before probability-based filtering. Unknown labels excluded; yes is the strict positive class.', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    for suffix in ['png', 'pdf']:
        fig.savefig(OUT / f'candidate_composition_common40.{suffix}', dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(summary.to_string())

if __name__ == '__main__':
    main()
