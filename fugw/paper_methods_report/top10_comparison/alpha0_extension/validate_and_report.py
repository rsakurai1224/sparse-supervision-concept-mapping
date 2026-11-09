"""Verify reference-policy comparisons and write the alpha-extension report."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
items=json.loads((HERE/'inputs.json').read_text())
frame=pd.read_csv(HERE/'metrics.csv',low_memory=False)
assert not (frame.status=='failed').any()
assert frame[frame.learner=='raw_pi'].groupby(['reference_policy','alpha']).size().eq(360).all()
for item in items:
    suffix=Path('runs')/item['embedding']/item['pattern']
    strict=HERE/'strict'/suffix;broad=HERE/'broad'/suffix
    s=pd.read_csv(strict/'evaluation_labels.csv');b=pd.read_csv(broad/'evaluation_labels.csv')
    assert s.row_id.equals(b.row_id)
    assert np.array_equal(s.reference_label,s.relation.eq('yes').astype(int))
    assert np.array_equal(b.reference_label,b.relation.isin(['yes','related']).astype(int))
    original=pd.read_csv(item['path'],keep_default_na=False)
    expected=original.index[original.relation.isin(['yes','related','no'])]
    assert set(s.row_id).issubset(expected)
    for seed in [42,43,44,45,46]:
        st=pd.read_csv(strict/f'seed{seed}/frac0.05/training_labels.csv')
        bt=pd.read_csv(broad/f'seed{seed}/frac0.05/training_labels.csv')
        assert st.row_id.equals(bt.row_id)
        assert not set(st.row_id).intersection(s.row_id)
coverage=pd.read_csv(HERE/'label_coverage.csv')
summary=pd.read_csv(HERE/'by_alpha.csv')
unavailable=frame[frame.status!='completed']
validation=dict(n_conditions=len(items),n_policies=2,n_seeds=5,
    expected_fits=2880,n_skipped_fits=len(unavailable),n_failed_fits=0,
    same_training_and_evaluation_row_ids_across_policies=True,
    training_evaluation_disjoint=True,positive_label_definitions_verified=True,
    excluded_rows=int(coverage.opus_unresolved.sum()),total_candidate_rows=int(coverage.total.sum()))
(HERE/'validation.json').write_text(json.dumps(validation,indent=2))
lines=['# Informa–GWAS alpha=0 extension: Opus-reference evaluation','',
'All 36 parameter combinations: alpha={0,0.1,0.5,0.9}, rho={1,10,50}, epsilon={1e-3,1e-4,1e-5}.',
'Eight embeddings; 72 conditions per alpha. 5% training, fixed 20% evaluation, five training seeds.',
'Class-balanced logistic regression uses pi+C+M with the archived fold-local preprocessing and regularization search.',
'At alpha=0, C is identically zero in all 72 raw mapping files.', '',
'References are existing claude-opus-4-5 labels, transferred only by exact ordered text pairs. '
'These are newly fitted models for ALL alphas, not an alpha=0 addition to the older OpenAI-reference averages.',
'No new API requests. Sixteen unresolved unique pairs (379/381888 candidate rows, about 0.10%) are excluded '
'before fixed-seed train/evaluation splitting. Metrics are conditional on valid Opus judgements; exclusions may be nonrandom.',
'Unknown labels are never assigned negative. Strict and broad policies use identical training/evaluation row IDs.', '',
'Strict policy: yes positive, related/no negative. Broad policy: yes/related positive, no negative.', '',
summary.to_string(index=False),'','Coverage:',coverage.groupby('alpha')[['total','opus_unresolved']].sum().to_string(),
'','Validation:',json.dumps(validation,indent=2),'',
'Average successful seeds within conditions, then weight conditions and embeddings equally. '
'Skipped training fits, if any, are listed in unavailable_fits.csv. Raw-score ranking is invariant across seeds.',
'Parameter settings share concepts. These descriptive means are not significance tests or expert-ground-truth validation.',
'Label-policy differences change the classification target; compare models within a policy. '
'Do not interpret between-judge or between-policy changes as model improvement.']
(HERE/'README.md').write_text('\n'.join(lines)+'\n')
print(summary.to_string(index=False));print(json.dumps(validation,indent=2))
