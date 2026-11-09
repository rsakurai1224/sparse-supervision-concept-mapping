"""Integration checks: use a Python environment with sklearn >=1.7."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.neural_network import MLPClassifier
from compare_nonlinear_models import WeightedMLPClassifier, parse_features
from compare_sample_fractions import make_split

BASE = Path(__file__).resolve().parent


class NonlinearTests(unittest.TestCase):
    def test_feature_selection_is_explicit_and_canonical(self):
        self.assertEqual(parse_features(['M', 'pi']), ['pi', 'M'])
        self.assertEqual(parse_features(['c_source+pi_score', 'C']), ['pi', 'C'])
        self.assertEqual(parse_features(['M']), ['M'])
        with self.assertRaises(ValueError):
            parse_features(['truth'])

    def test_balanced_mlp_uses_only_fit_labels(self):
        captured = {}
        def fake_fit(estimator, X, y, **kwargs):
            captured.update(kwargs)
            estimator.classes_ = np.unique(y)
            estimator.n_features_in_ = X.shape[1]
            return estimator
        model = clone(WeightedMLPClassifier(hidden_layer_sizes=(4,)))
        with patch.object(MLPClassifier, 'fit', fake_fit):
            model.fit(np.zeros((10, 2)), np.array([0] * 8 + [1] * 2))
        self.assertTrue(np.allclose(captured['sample_weight'], [.625] * 8 + [2.5] * 2))
        self.assertTrue(np.array_equal(model.classes_, [0, 1]))

    def test_parallel_models_resume_and_changed_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / 'output/openai'
            experiment = root / 'sample_frac_experiments/openai'
            destination = root / 'results'
            rng = np.random.default_rng(19)
            y = np.arange(200) % 2
            name = 'feat_source_truepairs0_2_to_feat_target_truepairs0_2'
            for alpha in [0, .5]:
                folder = inputs / f'alpha{alpha:.2f}_rho1_eps1e-03'
                folder.mkdir(parents=True)
                data = pd.DataFrame({'source_idx': np.arange(200), 'target_idx': np.arange(200),
                    'source_label': np.arange(200), 'target_label': np.where(y, np.arange(200), -1),
                    'pi_score': y + rng.normal(0, .5, 200),
                    'c_source': np.zeros(200) if alpha == 0 else 1 - y + rng.normal(0, .5, 200),
                    'm_source': 1 - y + rng.normal(0, .7, 200)})
                data.to_csv(folder / f'{name}.csv', index=False)
                ids, _ = make_split(200, .2, 2026, [42], [.2])
                saved = experiment / folder.name / name
                saved.mkdir(parents=True)
                pd.DataFrame({'index': ids}).to_csv(saved / 'evaluation_indices.csv', index=False)
                data.insert(0, 'index', np.arange(200))
                data.iloc[ids].to_csv(saved / 'evaluation_labels.csv', index=False)
            (experiment / 'config.json').write_text(json.dumps({'root_dir': str(inputs),
                'eval_frac': .2, 'eval_seed': 2026, 'seeds': [42], 'sample_fracs': [.2]}))
            pd.DataFrame({'truepairs': ['truepairs0_2']}).to_csv(experiment / 'evaluation_summary.csv', index=False)
            command = [sys.executable, str(BASE / 'compare_nonlinear_models.py'),
                '--features', 'pi', 'C', '--experiment-dir', str(experiment),
                '--output-dir', str(destination), '--sample-fracs', '.2',
                '--cv-folds', '2', '--cs', '1', '--n-jobs', '2',
                '--hgb-leaf-nodes', '3', '--hgb-l2', '1', '--hgb-iterations', '10',
                '--hgb-min-samples-leaf', '2', '--mlp-widths', '4',
                '--mlp-alphas', '.1', '--mlp-max-iter', '100']
            env = dict(os.environ, MPLCONFIGDIR='/tmp/mesh-mpl', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
            def run(cmd=command, success=True):
                result = subprocess.run(cmd, capture_output=True, text=True, env=env)
                if success:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                return result
            run()
            results = pd.read_csv(destination / 'evaluation_summary.csv')
            self.assertEqual(len(results), 14)
            self.assertEqual(set(results.learner), {'raw_pi', 'logistic', 'hgb', 'mlp'})
            self.assertEqual(set(results.feature_set), {'pi+C'})
            self.assertTrue(results.roc_auc.notna().all())
            self.assertEqual(len(pd.read_csv(destination / 'paired_vs_logistic.csv')), 8)
            self.assertEqual(len(pd.read_csv(destination / 'calibration_paired_differences.csv')), 6)
            files = list(destination.rglob('predictions.csv'))
            original = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
            run()
            self.assertEqual(original, {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files})
            files[0].write_text('corrupt\n')
            run()
            self.assertEqual(hashlib.sha256(files[0].read_bytes()).hexdigest(), original[files[0]][1])
            # The selected features cannot silently change in an existing run.
            changed = command.copy()
            changed[changed.index('--features') + 2] = 'M'
            self.assertIn('Resume config/code/input/dependencies differ', run(changed, False).stderr)
            # An M-only run in its own destination really uses one input column.
            one = command.copy()
            one[one.index('--features') + 1:one.index('--experiment-dir')] = ['M']
            one[one.index('--output-dir') + 1] = str(root / 'm_only')
            one += ['--models', 'hgb', '--max-inputs', '1']
            run(one)
            model_info = json.loads(next((root / 'm_only').rglob('model_info.json')).read_text())
            self.assertEqual(model_info['features'], ['m_source'])


if __name__ == '__main__':
    unittest.main()
