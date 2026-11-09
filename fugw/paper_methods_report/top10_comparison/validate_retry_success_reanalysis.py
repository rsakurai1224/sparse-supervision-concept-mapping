"""Validate restored-reference analysis and produce before/after tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OLD=Path(__file__).resolve().parent/'alpha0_extension'
NEW=OLD/'with_retry_successes'
items=json.loads((NEW/'inputs.json').read_text())
restored=pd.read_csv(NEW/'restored_occurrences.csv')
config=json.loads((NEW/'evaluation_config.json').read_text())
extras=[]
for item in items:
    raw=pd.read_csv(item['path'],keep_default_na=False)
    oldraw=pd.read_csv(OLD/'judged'/item['pattern']/Path(item['path']).name,keep_default_na=False)
    known=oldraw.relation.isin(['yes','related','no'])
    assert raw.loc[known,'relation'].equals(oldraw.loc[known,'relation'])
    for col in ['pi_score','c_source','m_source']:
        assert np.allclose(raw[col],oldraw[col],rtol=1e-12,atol=1e-16)
    new_valid=set(raw.index[raw.relation.isin(['yes','related','no'])])
    added=set(raw.index)-set(oldraw.index[known])
    added &= new_valid
    policy_ids={}
    for policy in ['strict','broad']:
        suffix=Path(policy)/'runs'/item['embedding']/item['pattern']
        ev=pd.read_csv(NEW/suffix/'evaluation_labels.csv')
        oldev=pd.read_csv(OLD/suffix/'evaluation_labels.csv')
        assert set(oldev.row_id).issubset(ev.row_id)
        assert set(ev.row_id)-set(oldev.row_id)<=added
        assert set(ev.row_id)<=new_valid
        truth=ev.relation.eq('yes') if policy=='strict' else ev.relation.isin(['yes','related'])
        assert np.array_equal(truth.astype(int),ev.reference_label)
        train_ids={}
        for seed in config['seeds']:
            suffix2=Path(f'seed{seed}/frac0.05/training_labels.csv')
            tr=pd.read_csv(NEW/suffix/suffix2);oldtr=pd.read_csv(OLD/suffix/suffix2)
            assert set(oldtr.row_id).issubset(tr.row_id)
            assert set(tr.row_id)-set(oldtr.row_id)<=added
            assert not set(tr.row_id)&set(ev.row_id)
            train_ids[seed]=set(tr.row_id)
            if policy=='strict':
                extras.append(dict(pattern=item['pattern'],embedding=item['embedding'],seed=seed,
                    new_evaluation_rows=len(set(ev.row_id)-set(oldev.row_id)),
                    new_training_rows=len(set(tr.row_id)-set(oldtr.row_id)),n_train=len(tr),n_eval=len(ev)))
        policy_ids[policy]=(set(ev.row_id),train_ids)
    assert policy_ids['strict']==policy_ids['broad']

frame=pd.read_csv(NEW/'metrics.csv',low_memory=False)
assert not frame.status.eq('failed').any()
assert frame[frame.learner=='raw_pi'].groupby(['reference_policy','alpha']).size().eq(360).all()
after=pd.read_csv(NEW/'by_alpha.csv');before=pd.read_csv(OLD/'by_alpha.csv')
comparison=after.merge(before,on=['reference_policy','alpha','learner'],suffixes=('_after','_before'),validate='one_to_one')
for metric in ['precision_at_10','roc_auc']:
    comparison[f'delta_{metric}']=comparison[f'{metric}_after']-comparison[f'{metric}_before']
comparison.to_csv(NEW/'before_after_by_alpha.csv',index=False)
pd.DataFrame(extras).to_csv(NEW/'split_augmentation.csv',index=False)
coverage=pd.read_csv(NEW/'coverage.csv')
assert coverage.restored.sum()==38 and coverage.excluded.sum()==341
validation=dict(n_unique_pairs_restored=6,n_candidate_rows_restored=38,n_remaining_unresolved_pairs=10,
    n_remaining_excluded_rows=341,n_conditions=288,n_failed=int(frame.status.eq('failed').sum()),
    n_skipped=int(frame.status.eq('skipped').sum()),
    all_previous_train_eval_memberships_preserved=True,only_restored_rows_added=True,
    identical_splits_between_reference_policies=True,train_eval_disjoint=True,raw_features_unchanged=True)
(NEW/'validation.json').write_text(json.dumps(validation,indent=2))
lines=['# Reanalysis incorporating six successful Opus retry answers','',
'Uses existing Opus 4.5 labels plus six valid end_turn/status=0 answers from the retry. '
'No new API requests. Old labels, responses, analyses and raw mapping features are unchanged.',
'Restored 38 mapping rows from six unique pairs. Ten unresolved unique pairs remain excluded (341/381888 rows).',
'WHIM syndrome retry relation is retained as returned (related); its explanation is internally inconsistent, '
'so syntactic API success should not be read as expert adjudication.',
'All previous train/evaluation memberships are preserved. Newly restored rows are assigned by fixed '
'label-independent hashes: 20% probability to evaluation; remaining restored rows have per-seed '
'training probability 0.05/0.8. Thus train/eval sizes are nominally 5%/20%, with realized counts recorded.',
'Strict and broad analyses use identical rows. Fixed-split restoration avoids reshuffling previously evaluated '
'candidates merely because the eligible-row count increased. This is an explicit extension of the old protocol.',
'Features: pi+C+M. Per-condition models with training-fold preprocessing and the same CV hyperparameters.',
'Average successful seeds within condition, then conditions equally. Same grid: '
'alpha={0,0.1,0.5,0.9}, rho={1,10,50}, epsilon={1e-3,1e-4,1e-5}; eight embeddings.',
'','Results:',after.to_string(index=False),'','Before/after:',comparison.to_string(index=False),
'','Coverage:',coverage.groupby('alpha')[['total','valid','excluded','restored']].sum().to_string(),
'','Validation:',json.dumps(validation,indent=2),
'','Comparisons are descriptive, not significance tests. Remaining exclusions can be nonrandom. '
'Broad yes/related positives measure relatedness or equivalence rather than equivalence alone.']
(NEW/'README.md').write_text('\n'.join(lines)+'\n')
print(after.to_string(index=False));print(json.dumps(validation,indent=2))
