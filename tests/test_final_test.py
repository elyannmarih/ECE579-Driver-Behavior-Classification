"""Exercise the freeze/evaluate boundary using synthetic data only."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import final_test as final


class FinalTestChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'results'
        self.models = Path(self.temp.name) / 'models'
        rng = np.random.default_rng(42)
        w = rng.normal(size=(30, 50, 9))
        w[:, :, 0] = np.repeat(np.arange(1, 6), 6)[:, None]
        x_rf, frame = final.features(w)
        groups = np.repeat(final.rf.TRAIN_DRIVERS, 6)
        y = np.tile(final.LABELS, 10)
        frame['driver'] = np.repeat(np.arange(1, 6), 6)
        frame['label'] = y
        self.development = (x_rf, frame, y, groups, [])
        test_w = rng.normal(size=(6, 50, 9))
        test_w[:, :, 0] = 6
        test_rf, test_gb = final.features(test_w)
        self.test_data = (test_rf, test_gb, np.tile(final.LABELS, 2))
        self.test_path = Path(self.temp.name) / 'test.csv'
        self.test_path.write_text('synthetic-test-input', encoding='utf-8')

    def freeze(self):
        tiny = dict(n_estimators=[2, 3], max_depth=[2], min_samples_split=[2],
                    min_samples_leaf=[1], max_features=['sqrt'], class_weight=[None])
        rf_select, gb_select = final.rf.hyperparameter_tuning, final.gb.select_hyperparameters
        seen = []

        def check_rf(x, y, groups, jobs):
            self.assertEqual(set(groups), set(final.rf.TRAIN_DRIVERS))
            seen.append('rf')
            return rf_select(x, y, groups, jobs=jobs)

        def check_gb(frame, cols):
            self.assertEqual(set(frame.driver), {1, 2, 3, 4, 5})
            seen.append('gb')
            return gb_select(frame, cols)

        with patch.object(final, 'load_development', return_value=self.development), \
                patch.object(final, 'load_test', side_effect=AssertionError('D6 read during training')), \
                patch.object(final.rf, 'parameter_distributions', return_value=tiny), \
                patch.object(final.rf, 'N_ITER', 2), \
                patch.object(final.rf, 'hyperparameter_tuning', side_effect=check_rf), \
                patch.object(final.gb, 'N_ESTIMATORS_GRID', (2, 3)), \
                patch.object(final.gb, 'LEARNING_RATES', (.1,)), \
                patch.object(final.gb, 'select_hyperparameters', side_effect=check_gb), \
                contextlib.redirect_stdout(io.StringIO()):
            protocol = final.train(self.output, self.models, jobs=1)
        self.assertEqual(seen, ['rf', 'gb'])
        self.assertFalse(protocol['d6_loaded_during_training'])
        self.assertFalse((self.output / 'evaluation_started.json').exists())
        return protocol

    def test_train_freezes_both_models_without_test_access(self):
        protocol = self.freeze()
        self.assertEqual(protocol['n_train'], 30)
        for name, expected in protocol['model_sha256'].items():
            self.assertEqual(final.digest(self.models / f'{name}.pkl'), expected)
        with patch.object(final, 'load_development', side_effect=AssertionError('unexpected retrain')):
            with self.assertRaises(FileExistsError):
                final.train(self.output, self.models)

    def test_evaluation_predicts_once_per_model_and_never_fits(self):
        self.freeze()
        calls = []
        original_rf = final.rf.RandomForestClassifier.predict
        original_gb = final.gb.GradientBoostingClassifier.predict

        def predict_rf(model, x):
            calls.append('rf')
            return original_rf(model, x)

        def predict_gb(model, x):
            calls.append('gb')
            return original_gb(model, x)

        with patch.object(final, 'TEST_PATH', self.test_path), \
                patch.object(final, 'load_test', return_value=self.test_data) as loader, \
                patch.object(final.rf.RandomForestClassifier, 'fit', side_effect=AssertionError('refit during test')), \
                patch.object(final.gb.GradientBoostingClassifier, 'fit', side_effect=AssertionError('refit during test')), \
                patch.object(final.rf.RandomForestClassifier, 'predict', new=predict_rf), \
                patch.object(final.gb.GradientBoostingClassifier, 'predict', new=predict_gb), \
                contextlib.redirect_stdout(io.StringIO()):
            summary = final.evaluate(self.output, self.models)
            self.assertEqual(loader.call_count, 1)
            with self.assertRaises(FileExistsError):
                final.evaluate(self.output, self.models)
            self.assertEqual(loader.call_count, 1)
        self.assertEqual(calls, ['rf', 'gb'])
        self.assertEqual(summary['n_test'], 6)
        frozen = json.loads((self.output / 'frozen_protocol.json').read_text())
        self.assertEqual(summary['selected_parameters'], frozen['selected_parameters'])
        self.assertEqual(summary['frozen_protocol_sha256'], final.digest(self.output / 'frozen_protocol.json'))

    def test_changed_model_is_rejected_before_test_access(self):
        self.freeze()
        path = self.models / 'random_forest.pkl'
        path.write_bytes(path.read_bytes() + b'changed')
        with patch.object(final, 'load_test', side_effect=AssertionError('unexpected test access')):
            with self.assertRaisesRegex(ValueError, 'Model changed'):
                final.evaluate(self.output, self.models)
        self.assertFalse((self.output / 'evaluation_started.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
