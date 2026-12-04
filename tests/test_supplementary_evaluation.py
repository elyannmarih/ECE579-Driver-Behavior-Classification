"""Check class alignment and dependence-aware resampling without project data."""
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import supplementary_evaluation as study


class SupplementTests(unittest.TestCase):
    def test_probability_class_order_and_tie_predictions(self):
        class Model:
            classes_ = np.array(['AGGRESSIVE', 'DROWSY', 'NORMAL'])
            def predict_proba(self, X):
                return np.array([[.4, .4, .2], [.1, .2, .7]])
            def predict(self, X):
                return np.array(['AGGRESSIVE', 'NORMAL'])
        p, labels = study.probability_columns(Model(), None)
        np.testing.assert_allclose(p, [[.2, .4, .4], [.7, .2, .1]])
        self.assertEqual(labels.tolist(), ['AGGRESSIVE', 'NORMAL'])

    def test_outer_driver_excluded(self):
        groups = np.repeat(study.DRIVERS, 9)
        for driver in study.DRIVERS:
            train, test = study.outer_masks(groups, driver)
            self.assertNotIn(driver, groups[train])
            self.assertEqual(set(groups[test]), {driver})
        with self.assertRaises(ValueError):
            study.outer_masks(np.append(groups, 'D6'), 'D1')

    def test_blocks_keep_session_lengths_and_contiguity(self):
        sessions = np.repeat([1, 2, 3], [13, 17, 19])
        a = study.circular_session_indices(sessions, 6, 50, np.random.default_rng(42))
        b = study.circular_session_indices(sessions, 6, 50, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(sessions[a], np.broadcast_to(sessions, a.shape))
        offset = 0
        for n in [13, 17, 19]:
            for start in range(0, n, 6):
                block = a[:, offset+start:offset+min(start+6, n)]-offset
                np.testing.assert_array_equal(np.diff(block, axis=1) % n, np.ones((50, block.shape[1]-1)))
            offset += n
        with self.assertRaises(ValueError):
            study.circular_session_indices([1, 2, 1], 1, 5, np.random.default_rng(1))

    def test_resampled_macro_f1_matches_sklearn_including_absent_class(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        pred = np.array([0, 1, 1, 2, 2, 0])
        indices = np.array([[0, 1, 2, 3, 4, 5], [0, 0, 1, 2, 2, 3], [4, 4, 4, 4, 4, 4]])
        actual = study.macro_f1_from_codes(y, pred, indices)
        expected = [f1_score(y[i], pred[i], labels=[0, 1, 2], average='macro', zero_division=0) for i in indices]
        np.testing.assert_allclose(actual, expected, atol=1e-15)


if __name__ == '__main__':
    unittest.main()
