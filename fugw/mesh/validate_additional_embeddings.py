"""Validate a completed additional-embedding experiment and write its report."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from compare_feature_combinations import digest,score_metrics

BASE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--model',required=True);args=p.parse_args()
root=BASE/'embedding_comparison'/args.model
config=json.loads((root/'config.json').read_text())
summary=pd.read_csv(root/'evaluation_summary.csv')
keys=['input_file','seed','sample_frac','model','stage']
assert not summary.duplicated(keys).any() and len(summary)==21600
assert summary.n_eval.eq(3096).all()
assert summary.groupby('sample_frac').n_train.first().to_dict()=={.05:774,.1:1548,.2:3096,.4:6192}
assert summary[['precision_at_10','roc_auc','ap']].notna().all().all()
checks=0;recomputed=0
for item in config['inputs']:
    source=Path(item['path']);assert digest(source)==item['sha256']
    split=root/'splits'/source.parent.name/source.stem
    ev=pd.read_csv(split/'evaluation_labels.csv')
    y=ev.source_label.eq(ev.target_label).to_numpy(dtype=int)
    for seed in config['split_config']['seeds']:
        previous=set()
        for fraction in [.05,.1,.2,.4]:
            folder=root/'runs'/source.parent.name/source.stem/f'seed{seed}'/f'frac{fraction:g}'
            check=json.loads((folder/'checkpoint.json').read_text())
            for name,sha in check['files'].items():assert digest(folder/name)==sha
            train=set(pd.read_csv(folder/'training_indices.csv')['index'])
            assert not train.intersection(ev['index']) and previous<=train
            previous=train;checks+=1
            # Independently re-evaluate saved score vectors on selected boundary conditions.
            if seed==42 and item['truepairs'] in ['truepairs0_2','truepairs1_0']:
                pred=pd.read_csv(folder/'predictions.csv')
                assert pred['index'].equals(ev['index'])
                assert np.array_equal(pred.truth,y)
                expected=summary[(summary.input_file==str(source))&(summary.seed==seed)&(summary.sample_frac==fraction)]
                prevalence=expected.train_positive_rate.iloc[0]
                for column,model,stage in [('raw_pi','raw_pi','score'),('pi+C+M__calibrated','pi+C+M','calibrated')]:
                    calculated=score_metrics(y,pred[column],prevalence,[10])
                    saved=expected[(expected.model==model)&(expected.stage==stage)].iloc[0]
                    assert np.isclose(calculated['roc_auc'],saved.roc_auc,atol=1e-10)
                    assert np.isclose(calculated['precision_at_10'],saved.precision_at_10,atol=1e-10)
                    recomputed+=1
assert checks==3600
validation=dict(status='passed',n_conditions=180,n_seed_fraction_checkpoints=checks,
    all_checkpoint_hashes_valid=True,nested_training_sets=True,train_eval_disjoint=True,
    n_recomputed_prediction_metric_checks=recomputed,n_missing_ranking_metrics=0)
(root/'validation.json').write_text(json.dumps(validation,indent=2))
overall=pd.read_csv(root/'overall.csv')
lines=[f'# MeSH {args.model}: feature ablation and label-fraction comparison','',
'Scope: 36 FUGW settings (alpha=0/0.1/0.5/0.9, rho=1/10/50, epsilon=1e-3/1e-4/1e-5) x five overlap levels = 180 conditions.',
'Reference: original MeSH record identifier equality. Candidate list: 15,480 one-to-one pairs per condition.',
'Fixed disjoint evaluation: 3,096 candidates. Five training seeds (42–46). Nested training sizes: 774, 1548, 3096, 6192.',
'Feature ablation: all seven nonempty pi/C/M subsets at 5% training. Label fractions: pi+C+M at 5%,10%,20%,40%.',
'All fitted models use balanced L2 logistic regression, imputation/standardization inside CV folds, '
'five-fold stratified CV, ten regularization strengths and log-loss selection. '
'Prevalence correction estimates the target fraction only from training labels. '
'Ties use a fixed label-independent random order, seed 2026.',
'This matches the later OpenAI feature-ablation implementation. It is distinct from the older OpenAI '
'label-fraction experiment, which used different CV preprocessing and tie handling.',
'','Means average seeds within alignment, then give each of 180 conditions equal weight:',
overall.to_string(index=False),'', 'Validation:',json.dumps(validation,indent=2),
'','All raw features, old predictions, OpenAI results and manuscript files remain unchanged. '
'No API calls were made. Parameter conditions share concepts and are not independent biological replicates.']
(root/'README.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(validation,indent=2));print(overall.to_string(index=False))
