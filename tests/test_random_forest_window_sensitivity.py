"""Small checks of the sensitivity adapter and final-test access barrier."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import random_forest_window_sensitivity as study


class SensitivityChecks(unittest.TestCase):
    def test_features_and_driver_alignment_at_all_lengths(self):
        rng = np.random.default_rng(42)
        for length in (20, 50, 70):
            samples = rng.normal(size=(5, length, 9))
            built = {'samples': samples, 'driver': np.arange(1, 6),
                     'label': np.array(['NORMAL'] * 5)}
            X, y, groups = study.inputs_for_rf(built)
            expected = np.concatenate([samples.mean(1), samples.std(1),
                samples.min(1), samples.max(1), abs(samples).max(1)], axis=1)
            np.testing.assert_array_equal(X.to_numpy(), expected)
            self.assertEqual(groups.tolist(), ['D1', 'D2', 'D3', 'D4', 'D5'])
            np.testing.assert_array_equal(y, built['label'])

    def test_unexpected_driver_rejected_before_features(self):
        with self.assertRaises(ValueError):
            study.inputs_for_rf({'driver': np.arange(1, 7)})

    def test_final_test_paths_blocked_before_io(self):
        for path in ['C:/dataset/D6/raw.txt', 'C:/dataset/session-D6-NORMAL/raw.txt',
                     'C:/repo/data/test/sample.csv', 'C:/repo/data/validation/sample.csv',
                     'C:/repo/results/final_test/summary.json']:
            for event in ('open', 'os.listdir', 'os.scandir'):
                with self.assertRaises(PermissionError):
                    study.reject_test_access(event, (path,))
        study.reject_test_access('open', ('C:/dataset/D5/raw.txt',))


if __name__ == '__main__':
    unittest.main(verbosity=2)
