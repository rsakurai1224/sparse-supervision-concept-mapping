"""Reaggregate existing Informa results over the 27 restricted common settings."""
from pathlib import Path
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
common = json.loads((HERE/'protocol.json').read_text())['common_patterns']
broad = pd.read_csv(HERE/'informa_broad_refit_metrics.csv', low_memory=False)
restricted = broad[broad.pattern.isin(common) & (broad.rho != .1) & (broad.epsilon != .01)]
conditions = restricted[['pattern','alpha','rho','epsilon']].drop_duplicates().sort_values(['alpha','rho','epsilon'])
assert len(conditions) == 27
assert set(conditions.alpha) == {.1,.5,.9}
assert set(conditions.rho) == {1,10,50}
assert set(conditions.epsilon) == {.001,.0001,.00001}
conditions.to_csv(HERE/'informa_restricted27_conditions.csv', index=False)
report = ['# Informa–GWAS Catalog: restricted 27 settings', '',
          'Retain alpha={0.1,0.5,0.9}, rho={1,10,50}, epsilon={1e-3,1e-4,1e-5}; all 27 combinations.',
          'Reuse the fixed evaluation pairs and 5% training subsets. Logistic features: pi+C+M. '
          'Average successful seeds within each condition, then conditions equally. No new fits or API calls.', '']
for policy, path in [('broad', HERE/'informa_broad_refit_metrics.csv'),
                     ('strict',ROOT/'informa_gwascatalog/mesh_style_analysis/feature_ablation/evaluation_summary.csv')]:
    data = pd.read_csv(path, low_memory=False)
    chosen = data[data.pattern.isin(conditions.pattern) & (data.sample_frac == .05) &
                  (data.status == 'completed') &
                  ((data.learner == 'raw_pi') |
                   ((data.learner == 'logistic') & (data.feature_set == 'pi+C+M') & (data.stage == 'calibrated')))]
    assert chosen.groupby('learner').apply(lambda x: x.groupby(['embedding','pattern']).ngroups,
                                          include_groups=False).eq(216).all()
    metrics = ['precision_at_10','roc_auc']
    averaged = chosen.groupby(['embedding','pattern','learner'])[metrics].mean().reset_index()
    table = averaged.groupby(['embedding','learner'])[metrics].mean()
    overall = averaged.groupby('learner')[metrics].mean()
    averaged.to_csv(HERE/f'informa_{policy}_restricted27_by_condition.csv', index=False)
    table.to_csv(HERE/f'informa_{policy}_restricted27_by_embedding.csv')
    overall.to_csv(HERE/f'informa_{policy}_restricted27_overall.csv')
    report.extend([f'## {policy}', '', table.unstack().to_string(), '', 'Overall:',
                   overall.to_string(), '', f'Successful seed runs: {chosen.groupby("learner").size().to_dict()}', ''])
report.extend(['Broad: yes/related positive, no negative; models were refitted under this policy.',
               'Strict: yes positive, related/no negative; historical fitted models. Two strict clinicalmodernbert '
               'seed fits are unavailable; average available seeds within each condition. Baseline rankings are '
               'seed-invariant, and every condition remains represented.',
               'Broad-policy gains relative to strict-policy precision do not indicate improved equivalence matching. '
               'Parameter conditions share concepts; these are descriptive averages, not significance tests.'])
(HERE/'restricted27_report.txt').write_text('\n'.join(report)+'\n')
print('\n'.join(report))
