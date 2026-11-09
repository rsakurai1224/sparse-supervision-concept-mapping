"""Matched P@10 audit; keeps historical outputs unchanged. No API calls."""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import sys
import json
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper_methods_report/top10_comparison'
sys.path.insert(0, str(ROOT / 'informa_gwascatalog'))
import run_mesh_style_analysis as analysis


def p10(labels, scores, stable=False):
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    assert len(y) == len(s) and len(y) >= 10 and np.isfinite(s).all()
    order = (np.argsort(-s, kind='stable') if stable else
             np.lexsort((np.random.default_rng(2026).permutation(len(y)), -s)))
    return float(y[order[:10]].mean())


def mesh_tables():
    old = pd.read_csv(ROOT/'mesh/sample_frac_experiments/openai/evaluation_summary.csv')
    old = old[(old.sample_frac == .05) & (old.status == 'completed')].copy()
    baselines = {}
    for path in old.label_file.unique():
        f = pd.read_csv(path)
        y = f.source_label.eq(f.target_label).astype(int)
        baselines[path] = p10(y, f.pi_score, stable=True)
    old['raw_pi_p10'] = old.label_file.map(baselines)
    old['delta'] = old.precision_at_10 - old.raw_pi_p10
    old.to_csv(OUT/'mesh_original_sampling_paired.csv', index=False)
    avg = old.groupby(['input_file','truepairs'])[['raw_pi_p10','precision_at_10','delta']].mean()
    avg.groupby('truepairs').agg(['mean','std','count']).to_csv(OUT/'mesh_original_sampling_by_overlap.csv')
    matched = pd.read_csv(ROOT/'mesh/feature_ablation/openai/evaluation_summary.csv')
    matched = matched[(matched.sample_frac == .05) &
                      ((matched.stage == 'calibrated') | (matched.model == 'raw_pi'))]
    baseline = matched[matched.model == 'raw_pi'][['input_file','seed','precision_at_10']]
    paired = matched.merge(baseline, on=['input_file','seed'], suffixes=('','_baseline'), validate='many_to_one')
    paired['delta'] = paired.precision_at_10 - paired.precision_at_10_baseline
    avg = paired.groupby(['input_file','truepairs','model'])[['precision_at_10','precision_at_10_baseline','delta']].mean().reset_index()
    avg.groupby(['truepairs','model']).mean(numeric_only=True).to_csv(OUT/'mesh_matched_by_overlap.csv')
    avg.groupby('model')[['precision_at_10','precision_at_10_baseline','delta']].mean().to_csv(OUT/'mesh_matched_overall.csv')


def broad_read(path):
    frame, audit = ORIGINAL_READ(path)
    frame['reference_label'] = frame.relation.str.strip().str.lower().isin(['yes','related']).astype(int)
    return frame, audit


ORIGINAL_READ = analysis.read_input


def refit(item):
    config = json.loads((ROOT/'informa_gwascatalog/mesh_style_analysis/config.json').read_text())
    config.update(output_dir=OUT/'broad_refit', stages=['fractions'], sample_fracs=[.05])
    args = SimpleNamespace(**config)
    # The dedicated output root has a single, explicit broad-label policy.
    analysis.read_input = broad_read
    records, audit = analysis.run_input((args, item))
    return records


def informa_rescore(common):
    source = ROOT/'informa_gwascatalog/mesh_style_analysis'
    metrics = pd.read_csv(source/'feature_ablation/evaluation_summary.csv', low_memory=False)
    selected = metrics[(metrics.sample_frac == .05) & (metrics.stage == 'calibrated') &
                       (metrics.feature_set == 'pi+C+M') & (metrics.status == 'completed') &
                       metrics.pattern.isin(common)]
    rows = []
    for (embedding, pattern), group in selected.groupby(['embedding','pattern']):
        folder = source/'runs'/embedding/pattern
        evaluation = pd.read_csv(folder/'evaluation_labels.csv').set_index('row_id')
        for row in group.itertuples():
            pred = pd.read_csv(folder/f'seed{row.seed}'/'frac0.05/pi+C+M/logistic/predictions.csv')
            labels = evaluation.loc[pred.row_id]
            assert np.array_equal(pred.reference_label, labels.reference_label)
            for policy, truth in [('strict_yes',labels.reference_label),
                                  ('broad_yes_related',labels.relation.str.strip().str.lower().isin(['yes','related']))]:
                raw = p10(truth,pred.raw_pi)
                fitted = p10(truth,pred.calibrated_probability)
                if policy == 'strict_yes':
                    assert np.isclose(fitted,row.precision_at_10)
                rows.append(dict(embedding=embedding,pattern=pattern,seed=row.seed,policy=policy,
                                 raw_pi_p10=raw,model_p10=fitted,delta=fitted-raw,
                                 positive_fraction=float(np.mean(truth))))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'informa_existing_model_rescored_paired.csv',index=False)
    avg = result.groupby(['embedding','pattern','policy'])[['raw_pi_p10','model_p10','delta','positive_fraction']].mean().reset_index()
    avg.groupby(['embedding','policy']).mean(numeric_only=True).to_csv(OUT/'informa_existing_model_rescored_by_embedding.csv')


def summarize_refit(records):
    frame = pd.DataFrame(records)
    frame.to_csv(OUT/'informa_broad_refit_metrics.csv',index=False)
    good = frame[frame.status == 'completed']
    baseline = good[good.learner == 'raw_pi'][['embedding','pattern','seed','precision_at_10']]
    models = good[(good.learner == 'logistic') & (good.stage == 'calibrated')]
    paired = models.merge(baseline,on=['embedding','pattern','seed'],suffixes=('','_baseline'),validate='one_to_one')
    paired['delta'] = paired.precision_at_10 - paired.precision_at_10_baseline
    assert len(paired) == 1600 and not (frame.status != 'completed').any()
    historical = ROOT/'informa_gwascatalog/mesh_style_analysis/runs'
    for (embedding, pattern), group in paired.groupby(['embedding','pattern']):
        old_folder = historical/embedding/pattern
        new_folder = OUT/'broad_refit/runs'/embedding/pattern
        old_eval = pd.read_csv(old_folder/'evaluation_indices.csv').row_id
        new_eval = pd.read_csv(new_folder/'evaluation_indices.csv').row_id
        assert old_eval.equals(new_eval)
        for seed in group.seed:
            suffix = Path(f'seed{seed}/frac0.05/training_labels.csv')
            old_train = pd.read_csv(old_folder/suffix).row_id
            new_train = pd.read_csv(new_folder/suffix).row_id
            assert old_train.equals(new_train)
            assert not set(new_train).intersection(new_eval)
    paired.to_csv(OUT/'informa_broad_refit_paired.csv',index=False)
    avg = paired.groupby(['embedding','pattern'])[['precision_at_10','precision_at_10_baseline','delta','positive_rate_eval']].mean().reset_index()
    avg.groupby('embedding').mean(numeric_only=True).to_csv(OUT/'informa_broad_refit_by_embedding.csv')
    print('BROAD REFIT',len(paired),'seed runs; failures:',frame[frame.status!='completed'].shape[0],flush=True)
    print(avg.groupby('embedding').mean(numeric_only=True).to_string(),flush=True)
    (OUT/'validation.json').write_text(json.dumps(dict(
        n_refitted_conditions=320, n_refitted_seed_runs=len(paired),
        training_and_evaluation_row_ids_match_historical=True,
        training_evaluation_disjoint=True, n_failed_or_skipped=0,
        script_sha256=analysis.digest(__file__)),indent=2))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    mesh_tables()
    common = json.loads((ROOT/'informa_gwascatalog/mesh_style_analysis/coverage.json').read_text())['common_parameter_settings']
    assert len(common) == 40
    informa_rescore(common)
    config = json.loads((ROOT/'informa_gwascatalog/mesh_style_analysis/config.json').read_text())
    items = [item for item in config['inputs'] if item['pattern'] in common]
    assert len(items) == 320
    (OUT/'protocol.json').write_text(json.dumps(dict(label_policy='yes/related=1; no=0; other labels excluded',
        sample_frac=.05,common_patterns=common,n_conditions=len(items),
        refit_features='pi+C+M',base_config=str(ROOT/'informa_gwascatalog/mesh_style_analysis/config.json'),
        tie_policy='fixed label-independent random ordering, seed 2026; original MeSH sampling retains CSV order'),indent=2))
    with ProcessPoolExecutor(max_workers=8) as pool:
        records = [row for result in pool.map(refit,items) for row in result]
    summarize_refit(records)
