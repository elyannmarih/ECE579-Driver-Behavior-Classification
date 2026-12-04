"""Meaningful split/scaler/metric checks for supplementary fixed-fit diagnostics."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import train_test_diagnostics as study


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.groups = np.repeat(study.rf.TRAIN_DRIVERS, 12)
        self.y = np.tile(np.repeat(study.rf.CLASSES, 4), 5)
        self.X = pd.DataFrame({'signal': np.tile(np.arange(12), 5),
                               'driver_shift': np.repeat(np.arange(5)*100., 12)})

    def test_fixed_fit_excludes_heldout_driver(self):
        test = self

        class AuditedModel:
            def fit(self, X, y):
                test.assertFalse((X.driver_shift == 400).any())
                test.assertEqual(len(X), 48)
                self.classes_ = np.array(study.rf.CLASSES)
                return self

            def predict(self, X):
                return np.repeat('NORMAL', len(X))

        _, train, heldout, _, _ = study.fit_fixed(AuditedModel(), self.X, self.y,
                                                  self.groups, 'D5')
        self.assertEqual(set(self.groups[train]), set(study.rf.TRAIN_DRIVERS[:-1]))
        self.assertEqual(set(self.groups[heldout]), {'D5'})
        with self.assertRaises(ValueError):
            study.fit_fixed(AuditedModel(), self.X, self.y, self.groups, 'D6')

    def test_scaler_only_uses_training_rows(self):
        model = study.lr.make_model(.1, 'balanced')
        fitted, train, _, _, _ = study.fit_fixed(model, self.X, self.y, self.groups, 'D5', scaler=True)
        np.testing.assert_allclose(fitted.named_steps['scaler'].mean_, self.X.loc[train].mean())
        self.assertNotEqual(fitted.named_steps['scaler'].mean_[1], self.X.driver_shift.mean())

    def test_gap_is_training_minus_test(self):
        actual = np.array(study.rf.CLASSES * 3)
        poor = np.repeat('NORMAL', len(actual))
        row = study.diagnostics_row('random_forest', 'D1', actual, actual, actual, poor, {}, 'test')
        expected = 1 - f1_score(actual, poor, labels=study.rf.CLASSES, average='macro')
        self.assertAlmostEqual(row['macro_f1_gap'], expected)
        self.assertAlmostEqual(row['accuracy_gap'], 2/3)

    def test_configuration_reuses_archived_candidate(self):
        frame = pd.DataFrame([{'held_out_driver': 'D3', 'candidate': 0, 'selected': True,
                               'n_estimators': 171, 'max_depth': 6, 'min_samples_leaf': 3,
                               'min_samples_split': 4, 'max_features': 'sqrt', 'class_weight': None}])
        with patch.object(study.pd, 'read_csv', return_value=frame):
            params = study.selected_settings('random_forest', 'D3')
        self.assertEqual(params['n_estimators'], 171)
        self.assertEqual(params['max_depth'], 6)
        self.assertIsNone(params['class_weight'])
        self.assertEqual(study.make_model('random_forest', params).random_state, 42)


if __name__ == '__main__':
    unittest.main()
