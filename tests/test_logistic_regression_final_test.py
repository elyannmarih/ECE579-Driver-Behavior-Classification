"""Checks for supplementary final baseline selection and frozen evaluation."""
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import logistic_regression_final_test as final
import logistic_regression as lr


def frame():
    rng = np.random.default_rng(123)
    parts = []
    for driver in lr.DRIVERS:
        data = pd.DataFrame(rng.normal(size=(18,45)), columns=lr.feature_names())
        data['driver'], data['label'] = driver, lr.LABELS*6
        parts.append(data)
    return pd.concat(parts, ignore_index=True)


class FinalBaselineTests(unittest.TestCase):
    def test_all_thirty_real_fits_exclude_validation_driver(self):
        original, seen = lr.fit_predict, []

        def record(train, validation, c, weight):
            self.assertFalse(set(train.driver) & set(validation.driver))
            self.assertEqual(len(set(train.driver)), 4)
            self.assertEqual(len(set(validation.driver)), 1)
            seen.append((set(train.driver), set(validation.driver), c, weight))
            return original(train, validation, c, weight)

        with patch.object(lr, 'fit_predict', side_effect=record), contextlib.redirect_stdout(io.StringIO()):
            # A synthetic exact tie is allowed to stop, as in the original baseline.
            try:
                best, ranking, scores = final.select_final_settings(frame())
            except lr.SelectionTieError:
                ranking = None
        self.assertEqual(len(seen), 30)
        for driver in lr.DRIVERS:
            configurations = {(c,w) for tr, va,c,w in seen if va=={driver}}
            self.assertEqual(configurations, {(c,w) for c in lr.C_GRID for w in lr.CLASS_WEIGHTS})
        if ranking is not None:
            self.assertEqual(best['mean_inner_macro_f1'], max(r['mean_inner_macro_f1'] for r in ranking))
            for row in ranking:
                values = [r['macro_f1'] for r in scores if r['C']==row['C'] and r['class_weight']==row['class_weight']]
                self.assertAlmostEqual(row['mean_inner_macro_f1'], np.mean(values))

    def test_final_pipeline_fits_all_five_and_preserves_baseline_settings(self):
        development = frame()
        model = final.fit_final_pipeline(development, {'C':0.1,'class_weight':'balanced'})
        scaler = model.named_steps['scaler']
        np.testing.assert_allclose(scaler.mean_, development[lr.feature_names()].mean(axis=0), atol=1e-12)
        self.assertEqual(int(scaler.n_samples_seen_), len(development))
        params = model.named_steps['classifier'].get_params()
        self.assertEqual((params['C'],params['class_weight'],params['solver'],params['l1_ratio'],params['random_state']),
                         (0.1,'balanced','lbfgs',0.0,42))
        with self.assertRaises(ValueError):
            final.fit_final_pipeline(development.replace({'driver':{5:6}}), {'C':0.1,'class_weight':'balanced'})

    def test_training_guard_rejects_d6(self):
        code = ('import sys; from pathlib import Path; '
                f'sys.path.insert(0,{str(ROOT / "src")!r}); '
                'import logistic_regression_final_test as f; '
                'f.install_training_guard(f.MODELS); f.TEST_PATH.read_bytes()')
        result = subprocess.run([sys.executable,'-B','-c',code], capture_output=True, text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('training cannot access', result.stderr)

    def test_evaluation_requires_freeze_before_loading_d6(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(final, 'load_final_input') as load:
            with self.assertRaises(FileNotFoundError):
                final.evaluate(Path(directory), Path(directory)/'models')
            load.assert_not_called()

    def test_existing_results_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/'existing.txt').write_text('retain')
            with self.assertRaises(FileExistsError):
                final.train(path, path/'models')
            self.assertEqual((path/'existing.txt').read_text(),'retain')


if __name__ == '__main__':
    unittest.main()
