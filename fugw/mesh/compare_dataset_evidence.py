#!/usr/bin/env python3
"""Compare local MeSH, Informa--GWAS, and GWAS--DisGeNET evidence descriptively."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'mesh/cross_dataset_comparison'


def main():
    OUT.mkdir(exist_ok=True)
    information = {}
    loss_rows = []
    counts = []
    source_paths = []
    for dataset, relative in [('mesh', 'mesh/output/openai/M_C_distribution_fit_metrics.csv'),
                               ('informa_gwascatalog', 'informa_gwascatalog/output/M_C_distribution_fit_metrics.csv'),
                               ('gwascatalog_disgenet', 'gwascatalog_disgenet/output/M_C_distribution_fit_metrics.csv')]:
        path = ROOT / relative
        source_paths.append(path)
        frame = pd.read_csv(path)
        information[dataset] = {'diagnostic_conditions': len(frame),
            'alpha': sorted(frame.alpha.unique().tolist()),
            'rho': sorted(frame.rho.unique().tolist()),
            'epsilon': sorted(frame.epsilon.unique().tolist())}
        for filename, group in frame.groupby('pkl_filename'):
            counts.append(dict(dataset=dataset, filename=filename, conditions=len(group)))
        for parameter in ['alpha', 'rho', 'epsilon']:
            keys = ['pkl_filename'] + [p for p in ['alpha', 'rho', 'epsilon'] if p != parameter]
            pivot = frame.pivot(index=keys, columns=parameter, values='loss_total')
            difference = np.diff(pivot.to_numpy(), axis=1)
            loss_rows.append(dict(dataset=dataset, parameter=parameter,
                matched_adjacent_comparisons=int(np.isfinite(difference).sum()),
                increases=int((difference > 1e-12).sum()),
                decreases=int((difference < -1e-12).sum()),
                unchanged=int((np.abs(difference) <= 1e-12).sum())))
    pd.DataFrame(loss_rows).to_csv(OUT / 'matched_loss_trends.csv', index=False)
    pd.DataFrame(counts).to_csv(OUT / 'diagnostic_coverage.csv', index=False)
    inf = ROOT / 'informa_gwascatalog'
    source = inf / 'llmjudge_openai_sample_frac_sweep/evaluation_summary_all_sample_fracs.csv'
    source_paths.append(source)
    full = pd.read_csv(source)
    full['embedding'] = full.source.str.extract(r'Informa_(.*?)_features_to_GWAScatalog_')[0]
    strict = full[full.policy == 'strict'].copy()
    assert not strict.duplicated(['source', 'sample_frac', 'variant']).any()
    assert strict.groupby(['sample_frac', 'variant']).size().eq(401).all()
    strict.groupby(['sample_frac','variant'])[['brier','log_loss','n_train','n_calibration','n_test','test_prevalence']].mean().to_csv(OUT / 'informa_strict_learning_curve.csv')
    strict.groupby(['embedding','sample_frac','variant'])[['brier','log_loss','n_train','n_calibration','n_test']].agg(['mean','count']).to_csv(OUT / 'informa_strict_by_embedding.csv')
    policy = full.pivot(index=['source','sample_frac','variant'],columns='policy',values=['brier','log_loss'])
    information['informa_gwascatalog'].update(
        sources=strict.source.nunique(), embeddings=sorted(strict.embedding.unique().tolist()),
        strict_conservative_scores_identical=bool(np.array_equal(policy.xs('strict',axis=1,level=1),policy.xs('conservative',axis=1,level=1))),
        broad_inclusive_scores_identical=bool(np.array_equal(policy.xs('broad',axis=1,level=1),policy.xs('inclusive',axis=1,level=1))))
    corrected = []
    for fraction, group in strict.groupby('sample_frac'):
        paired = group.pivot(index='source',columns='variant',values=['brier','log_loss'])
        for metric in ['brier','log_loss']:
            raw, cal = paired[(metric,'raw')], paired[(metric,'calibrated')]
            corrected.append(dict(sample_frac=fraction, metric=metric, raw_mean=raw.mean(),
                calibrated_mean=cal.mean(), relative_reduction=1-cal.mean()/raw.mean(),
                improved_conditions=int((cal<raw-1e-10).sum()), total_conditions=len(raw)))
    pd.DataFrame(corrected).to_csv(OUT / 'informa_correction_effect.csv', index=False)
    # Confirm the saved predictions, rather than assuming the latest root README
    # describes the older completed sweep.
    verified = []
    relation_values = set()
    for source_name, metrics in strict[strict.sample_frac == .1].groupby('source'):
        relative = Path(source_name).relative_to('output').with_suffix('')
        folder = inf / 'llmjudge_openai_sample_frac_sweep/sample_frac_0.1' / relative / 'strict'
        prediction = pd.read_csv(folder / 'predictions.csv')
        later = pd.read_csv(inf / 'llmjudge_openai_sample_frac_sweep/sample_frac_0.9' / relative / 'strict/predictions.csv')
        relation_values.update(prediction.relation.dropna().unique())
        test = prediction[prediction.split == 'test']
        test = test[test.reference_label.notna()]
        later_test = later[(later.split == 'test') & later.reference_label.notna()]
        assert set(test['index']) == set(later_test['index'])
        calibration = prediction[(prediction.split == 'calibration') & prediction.reference_label.notna()]
        row = metrics[metrics.variant == 'calibrated'].iloc[0]
        assert np.isclose(calibration.reference_label.mean(), row.assumed_positive_rate)
        for variant, column in [('raw','raw_pred_prob'),('calibrated','calibrated_pred_prob')]:
            target = metrics[metrics.variant == variant].iloc[0]
            assert np.isclose(np.mean((test[column]-test.reference_label)**2), target.brier, atol=1e-12)
        verified.append(dict(source=source_name, rows=len(prediction), n_train=int((prediction.split=='train').sum()),
            n_calibration=len(calibration), n_test=len(test),
            training_positive_rate=prediction.loc[prediction.split=='train','reference_label'].mean(),
            calibration_positive_rate=calibration.reference_label.mean(),
            assumed_positive_rate=row.assumed_positive_rate))
    pd.DataFrame(verified).to_csv(OUT / 'informa_saved_split_audit.csv', index=False)
    information['informa_gwascatalog'].update(saved_prediction_conditions_verified=len(verified),
        saved_relation_values=sorted(relation_values), fixed_test_indices_verified_at_fractions=[.1,.9],
        prevalence_source='Independent calibration split labels, not sampled training labels',
        latest_yes_only_pipeline='No completed metrics found; run.err reports missing metadata.csv')
    adoption = pd.read_csv(inf / 'strict_mapping_figures/sample_frac_0.1/accepted_composition.csv')
    adoption[adoption.threshold.isin([.5,.8,.9,.95])].to_csv(OUT / 'informa_strict_threshold_example.csv', index=False)
    mesh = ROOT / 'mesh/nonlinear_comparison/openai/pi+C+M/hgb+logistic+mlp/seed_averaged_metrics.csv'
    source_paths.append(mesh)
    m = pd.read_csv(mesh)
    m[m.learner != 'raw_pi'].groupby(['learner','stage'])[['brier','log_loss']].mean().to_csv(OUT / 'mesh_probability_comparison.csv')
    information['source_fingerprints'] = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    information['comparison_scope'] = 'Descriptive triangulation; not a model transfer test, not pooled independent validation; source results unchanged.'
    (OUT / 'audit.json').write_text(json.dumps(information,indent=2)+'\n')
    print(json.dumps(information,indent=2))


if __name__ == '__main__':
    main()
