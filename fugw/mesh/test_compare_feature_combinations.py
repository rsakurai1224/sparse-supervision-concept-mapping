"""Run with: python -m unittest test_compare_feature_combinations.py"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from compare_feature_combinations import calibrate, score_metrics
from compare_sample_fractions import make_split

BASE = Path(__file__).resolve().parent


class ComparisonTests(unittest.TestCase):
    def test_calibration_changes_probability_not_ranking(self):
        y = np.array([0, 0, 1, 0, 1, 1])
        raw = np.array([.1, .3, .2, .5, .7, .9])
        adjusted, _ = calibrate(raw, .2)
        self.assertAlmostEqual(adjusted.mean(), .2)
        before = score_metrics(y, raw, .2, [2], probability=True)
        after = score_metrics(y, adjusted, .2, [2], probability=True)
        for metric in ['roc_auc', 'ap', 'precision_at_2', 'accuracy_top_prevalence']:
            self.assertAlmostEqual(before[metric], after[metric])
        self.assertNotAlmostEqual(before['brier'], after['brier'])
        self.assertTrue(np.isnan(score_metrics(y, raw, .2, [10])['precision_at_10']))
        self.assertTrue(np.isnan(score_metrics(y, raw, .2, [2])['brier']))

    def test_split_is_disjoint_nested_and_shared(self):
        evaluation, train = make_split(200, .2, 2026, [42, 43], [.05, .2, .4])
        for seed in [42, 43]:
            self.assertFalse(set(evaluation) & set(train[(seed, .4)]))
            self.assertTrue(set(train[(seed, .05)]) <= set(train[(seed, .2)]) <= set(train[(seed, .4)]))

    def test_parallel_end_to_end_resume_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / 'output/openai'
            experiment = root / 'sample_frac_experiments/openai'
            destination = root / 'feature_ablation/openai'
            rng = np.random.default_rng(12)
            y = np.arange(200) % 2
            for alpha in [0, .5]:
                folder = inputs / f'alpha{alpha:.2f}_rho1_eps1e-03'
                folder.mkdir(parents=True)
                name = 'feat_source_truepairs0_2_to_feat_target_truepairs0_2'
                data = pd.DataFrame({'source_idx': np.arange(200), 'target_idx': np.arange(200),
                    'source_label': np.arange(200), 'target_label': np.where(y == 1, np.arange(200), -1),
                    'pi_score': y + rng.normal(0, .5, 200),
                    'c_source': np.zeros(200) if alpha == 0 else 1 - y + rng.normal(0, .5, 200),
                    'm_source': 1 - y + rng.normal(0, .7, 200)})
                data.to_csv(folder / f'{name}.csv', index=False)
                evaluation, _ = make_split(200, .2, 2026, [42], [.2])
                saved = experiment / folder.name / name
                saved.mkdir(parents=True)
                pd.DataFrame({'index': evaluation}).to_csv(saved / 'evaluation_indices.csv', index=False)
                data.insert(0, 'index', np.arange(200))
                data.iloc[evaluation].to_csv(saved / 'evaluation_labels.csv', index=False)
            config = {'root_dir': str(inputs), 'eval_frac': .2, 'eval_seed': 2026,
                      'seeds': [42], 'sample_fracs': [.2]}
            (experiment / 'config.json').write_text(json.dumps(config))
            pd.DataFrame({'truepairs': ['truepairs0_2']}).to_csv(experiment / 'evaluation_summary.csv', index=False)
            command = [sys.executable, str(BASE / 'compare_feature_combinations.py'),
                       '--experiment-dir', str(experiment), '--output-dir', str(destination),
                       '--sample-fracs', '.2', '--cv-folds', '2', '--cs', '.1', '1', '--n-jobs', '2']
            env = dict(os.environ, MPLCONFIGDIR='/tmp/mesh-mpl', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
            def run():
                result = subprocess.run(command, capture_output=True, text=True, env=env)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run()
            metrics = pd.read_csv(destination / 'evaluation_summary.csv')
            self.assertEqual(len(metrics), 30)
            self.assertEqual(set(metrics.model), {'raw_pi', 'pi', 'C', 'M', 'pi+C', 'pi+M', 'C+M', 'pi+C+M'})
            constant = metrics[(metrics.pattern.str.contains('alpha0.00')) & (metrics.model == 'C')]
            self.assertTrue(np.allclose(constant.roc_auc, .5))
            files = list(destination.rglob('predictions.csv'))
            original = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
            run()
            self.assertEqual(original, {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files})
            files[0].write_text('corrupted checkpoint output\n')
            run()
            self.assertEqual(hashlib.sha256(files[0].read_bytes()).hexdigest(), original[files[0]][1])
            source = next(inputs.rglob('*.csv'))
            source.write_text(source.read_text() + '\n')
            result = subprocess.run(command, capture_output=True, text=True, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Resume config/code/input/dependencies differ', result.stderr)


if __name__ == '__main__':
    unittest.main()
