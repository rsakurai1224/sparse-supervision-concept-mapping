"""Descriptive comparison on the same FUGW conditions, each judge's reference labels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
BASE = Path(__file__).resolve().parent
OLD = BASE.parent/'informa_gwascatalog'/'mesh_style_analysis'
NEW = BASE/'mesh_style_analysis'
OUT = BASE/'openai_vs_claude_mapping'
OUT.mkdir(exist_ok=True)
a = pd.read_csv(OLD/'evaluation_summary.csv', low_memory=False)
b = pd.read_csv(NEW/'evaluation_summary.csv', low_memory=False)
keys = ['embedding','pattern','seed','sample_frac','learner','feature_set','stage']
metrics = ['brier','log_loss','roc_auc','ap','accuracy_at_half','train_positive_rate','positive_rate_eval']
matched = a[a.status.eq('completed')].merge(b[b.status.eq('completed')], on=keys, suffixes=('_openai','_claude'), validate='one_to_one')
for m in metrics:
    matched[m+'_delta'] = matched[m+'_claude']-matched[m+'_openai']
matched.to_csv(OUT/'paired_runs.csv',index=False)
condition_keys = ['embedding','pattern','sample_frac','learner','feature_set','stage']
cols = [m+s for m in metrics for s in ['_openai','_claude','_delta']]
means = matched.groupby(condition_keys)[cols].mean().reset_index()
means.to_csv(OUT/'seed_averaged_conditions.csv',index=False)
main=means[means.learner.eq('logistic') & means.feature_set.eq('pi+C+M') & means.stage.eq('calibrated')]
summary=main.groupby('sample_frac')[cols].mean()
summary['n_conditions']=main.groupby('sample_frac').size()
summary.to_csv(OUT/'fraction_summary.csv')
main.groupby(['embedding','sample_frac'])[cols].mean().to_csv(OUT/'embedding_fraction_summary.csv')
means[means.sample_frac.eq(.05)&means.learner.eq('logistic')&means.stage.eq('calibrated')].groupby('feature_set')[cols].mean().to_csv(OUT/'feature_summary.csv')
config_a=json.loads((OLD/'config.json').read_text());config_b=json.loads((NEW/'config.json').read_text())
lookup={(x['embedding'],x['pattern']):x for x in config_b['inputs']}
label_rows=[];confusion=pd.DataFrame(0,index=['yes','related','no'],columns=['yes','related','no'])
for item in config_a['inputs']:
    other=lookup[(item['embedding'],item['pattern'])]
    x=pd.read_csv(item['path']);y=pd.read_csv(other['path'])
    r=x.relation.fillna('').str.strip().str.lower();s=y.relation.fillna('').str.strip().str.lower()
    known=r.isin(confusion.index)&s.isin(confusion.index)
    confusion+=pd.crosstab(r[known],s[known]).reindex(index=confusion.index,columns=confusion.columns,fill_value=0)
    condition=Path(item['embedding'])/item['pattern']
    u=pd.read_csv(OLD/'runs'/condition/'evaluation_labels.csv');v=pd.read_csv(NEW/'runs'/condition/'evaluation_labels.csv')
    label_rows.append(dict(embedding=item['embedding'],pattern=item['pattern'],n_rows=len(x),n_paired=int(known.sum()),
        three_class_agreement=float((r[known]==s[known]).mean()),binary_agreement=float((r[known].eq('yes')==s[known].eq('yes')).mean()),
        openai_positive_rate=float(r[known].eq('yes').mean()),claude_positive_rate=float(s[known].eq('yes').mean()),
        eval_ids_identical=np.array_equal(u.row_id,v.row_id)))
labels=pd.DataFrame(label_rows);labels.to_csv(OUT/'label_comparison_by_condition.csv',index=False)
confusion.to_csv(OUT/'label_confusion.csv',index_label='openai_relation')
report=dict(shared_conditions=len(label_rows),paired_candidate_rows=int(labels.n_paired.sum()),
    three_class_agreement=float(np.average(labels.three_class_agreement,weights=labels.n_paired)),
    binary_agreement=float(np.average(labels.binary_agreement,weights=labels.n_paired)),
    openai_positive_rate=float(np.average(labels.openai_positive_rate,weights=labels.n_paired)),
    claude_positive_rate=float(np.average(labels.claude_positive_rate,weights=labels.n_paired)),
    conditions_with_identical_eval_ids=int(labels.eval_ids_identical.sum()),
    caveat='Metrics use each judge as its own reference; differing missing labels can change row splits. Results do not identify the more accurate judge. Repeated candidate rows are not independent observations.')
(OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
print(summary[['brier_openai','brier_claude','log_loss_openai','log_loss_claude','roc_auc_openai','roc_auc_claude','ap_openai','ap_claude','n_conditions']].to_string())
print('Feature comparison at 5%:')
print(pd.read_csv(OUT/'feature_summary.csv')[['feature_set','brier_openai','brier_claude']].to_string(index=False))
