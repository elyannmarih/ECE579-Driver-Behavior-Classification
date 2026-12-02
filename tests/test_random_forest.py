"""Protocol, feature preservation and output reconstruction checks for RF."""
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import ParameterSampler

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rf", ROOT / "src/random_forest.py")
rf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rf)


class RandomForestChecks(unittest.TestCase):
    def test_original_features_and_candidates_preserved(self):
        w = np.arange(3 * 50 * 9, dtype=float).reshape(3, 50, 9) - 301
        original = np.concatenate([w.mean(1), w.std(1), w.min(1), w.max(1), np.abs(w).max(1)], axis=1)
        np.testing.assert_array_equal(rf.extract_features(w), original)
        original_ranges = dict(n_estimators=randint(100, 500), max_depth=randint(3, 15),
                               min_samples_split=randint(2, 10), min_samples_leaf=randint(1, 5),
                               max_features=['sqrt', 'log2', .5], class_weight=[None, 'balanced'])
        expected = list(ParameterSampler(original_ranges, n_iter=30, random_state=42))
        actual = list(ParameterSampler(rf.parameter_distributions(), n_iter=rf.N_ITER, random_state=rf.RANDOM_STATE))
        self.assertEqual(expected, actual)
        self.assertEqual(rf.FEATURE_NAMES[:9], [name + '_MEAN' for name in rf.SIGNALS])

    def test_real_search_isolation_selection_and_saved_metrics(self):
        # First feature is the driver sentinel; every driver has all 3 classes.
        groups = np.repeat(rf.TRAIN_DRIVERS, 12)
        X = pd.DataFrame({'driver_sentinel': np.repeat(np.arange(1, 6), 12),
                          'signal': np.tile(np.arange(12), 5)})
        y = np.tile(np.repeat(rf.CLASSES, 4), 5)
        context, observed = {}, []
        original_tuning = rf.hyperparameter_tuning
        test = self

        class AuditedForest(RandomForestClassifier):
            def fit(self, X, y, sample_weight=None):
                drivers = set(np.asarray(X)[:, 0].astype(int))
                test.assertNotIn(context['outer'], drivers)
                test.assertIn(len(drivers), (3, 4))
                observed.append((context['outer'], drivers))
                self.audit_drivers = drivers
                return super().fit(X, y, sample_weight)

            def predict(self, X):
                evaluated = set(np.asarray(X)[:, 0].astype(int))
                test.assertFalse(self.audit_drivers & evaluated)
                if len(self.audit_drivers) == 3:
                    test.assertNotIn(context['outer'], evaluated)
                    test.assertEqual(self.audit_drivers | evaluated, set(range(1, 6)) - {context['outer']})
                else:
                    test.assertEqual(evaluated, {context['outer']})
                return super().predict(X)

        def audited_tuning(X, y, groups, jobs):
            missing = set(rf.TRAIN_DRIVERS) - set(groups)
            self.assertEqual(len(missing), 1)
            context['outer'] = int(missing.pop()[1:])
            return original_tuning(X, y, groups, jobs)

        tiny = dict(n_estimators=[3, 5], max_depth=[2], min_samples_split=[2],
                    min_samples_leaf=[1], max_features=['sqrt'], class_weight=[None])
        with patch.object(rf, 'RandomForestClassifier', AuditedForest), patch.object(rf, 'N_ITER', 2), \
                patch.object(rf, 'parameter_distributions', return_value=tiny), \
                patch.object(rf, 'hyperparameter_tuning', side_effect=audited_tuning), \
                contextlib.redirect_stdout(io.StringIO()):
            outputs = rf.lodo_eval(X, y, groups, jobs=1)
        folds, cm, selected, inner, predictions = outputs
        self.assertEqual(sum(len(drivers) == 3 for _, drivers in observed), 40)
        self.assertEqual(sum(len(drivers) == 4 for _, drivers in observed), 5)
        self.assertEqual(len(predictions), len(y))
        self.assertEqual(len(inner), 40)
        self.assertEqual(list(predictions.columns), ['driver', 'row', 'y_true', 'y_pred'])
        np.testing.assert_array_equal(cm, confusion_matrix(predictions.y_true, predictions.y_pred, labels=rf.CLASSES))
        for driver in rf.TRAIN_DRIVERS:
            rows = inner[inner.held_out_driver == driver]
            self.assertNotIn(driver, rows.inner_val_driver.unique())
            self.assertEqual(set(rows.inner_val_driver), set(rf.TRAIN_DRIVERS) - {driver})
            means = rows.groupby('candidate').macro_f1.mean()
            winner = selected[(selected.held_out_driver == driver) & selected.selected].iloc[0]
            self.assertEqual(winner.candidate, means.idxmax())
            self.assertAlmostEqual(winner.mean_inner_macro_f1, means.max())
            pred = predictions[predictions.driver == driver]
            fold = folds[folds.driver == driver].iloc[0]
            self.assertAlmostEqual(fold.macro_f1, f1_score(pred.y_true, pred.y_pred, labels=rf.CLASSES, average='macro'))
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            # Exercise JSON null serialization alongside a real class-weight string.
            folds.loc[folds.index[0], 'class_weight'] = 'balanced'
            rf.save_results(*outputs, input_paths=[], runtime_seconds=1, jobs=1, output_dir=folder)
            summary = json.loads((Path(folder) / 'summary.json').read_text())
            self.assertEqual(summary['folds'][0]['class_weight'], 'balanced')
            self.assertIsNone(summary['folds'][1]['class_weight'])
            self.assertAlmostEqual(summary['macro_f1_mean'], folds.macro_f1.mean())
            self.assertAlmostEqual(summary['macro_f1_std'], folds.macro_f1.std(ddof=1))
            np.testing.assert_array_equal(pd.read_csv(Path(folder) / 'confusion_matrix.csv', index_col=0), cm)
            self.assertEqual(summary['source_sha256_lf'], rf.file_hash(ROOT / 'src/random_forest.py', True))

    def test_macro_f1_includes_all_classes(self):
        scores = rf.classification_scores(['NORMAL'], ['NORMAL'])
        self.assertAlmostEqual(scores['macro_f1'], 1 / 3)

    def test_import_has_no_training_or_data_access(self):
        code = "import runpy; from unittest.mock import patch; from pathlib import Path; " \
               "p=Path(" + repr(str(ROOT / 'src/random_forest.py')) + "); " \
               "import pandas as pd; " \
               "guard=patch.object(pd, 'read_csv', side_effect=AssertionError('unexpected data access')); " \
               "guard.start(); runpy.run_path(str(p), run_name='rf_import_check')"
        result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, '')

    def test_paths_and_line_ending_hash(self):
        self.assertEqual(rf.TRAIN_DIR, ROOT / 'data' / 'train')
        with self.assertRaises(ValueError):
            rf.find_files('D6')  # Rejected before any filesystem lookup.
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / 'a.py', Path(folder) / 'b.py'
            a.write_bytes(b'x=1\ny=2\n'); b.write_bytes(b'x=1\r\ny=2\r\n')
            self.assertEqual(rf.file_hash(a, True), rf.file_hash(b, True))


if __name__ == '__main__':
    unittest.main(verbosity=2)
