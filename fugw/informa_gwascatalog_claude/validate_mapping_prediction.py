"""Validate completed Claude logistic prediction artifacts without refitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent / 'mesh_style_analysis'
completion = json.loads((root / 'completion.json').read_text())
assert completion['status'] == 'completed', completion
metrics = pd.read_csv(root / 'evaluation_summary.csv', low_memory=False)
assert not metrics.status.eq('failed').any()
checked = 0
max_error = 0.
for evaluation_path in sorted((root / 'runs').glob('*/*/evaluation_labels.csv')):
    evaluation = pd.read_csv(evaluation_path)
    eval_ids = set(evaluation.row_id)
    for training_path in evaluation_path.parent.glob('seed*/frac*/training_labels.csv'):
        train = pd.read_csv(training_path)
        assert not eval_ids.intersection(train.row_id), training_path
        target = train.reference_label.mean()
        for prediction_path in training_path.parent.glob('*/logistic/predictions.csv'):
            pred = pd.read_csv(prediction_path)
            assert np.array_equal(pred.row_id, evaluation.row_id), prediction_path
            assert np.array_equal(pred.reference_label, evaluation.reference_label), prediction_path
            probabilities = pred[['raw_probability', 'calibrated_probability']].to_numpy()
            assert np.isfinite(probabilities).all(), prediction_path
            assert ((probabilities >= 0) & (probabilities <= 1)).all(), prediction_path
            error = abs(pred.calibrated_probability.mean() - target)
            assert error < 1e-7, (prediction_path, error)
            max_error = max(max_error, error)
            checked += 1
expected = len(metrics[(metrics.learner == 'logistic') & (metrics.stage == 'calibrated') & (metrics.status == 'completed')])
assert checked == expected, (checked, expected)
report = dict(status='passed', input_conditions=completion['input_conditions'],
              prediction_files_checked=checked, max_prevalence_error=max_error,
              skipped_fits=int(((metrics.learner=='logistic') & (metrics.status=='skipped')).sum()),
              failed_records=int(metrics.status.eq('failed').sum()))
(root / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
