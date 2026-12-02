"""Exercise the actual nested search on synthetic drivers before the full run."""
import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import gradient_boosting_random_search as study


class StudyTests(unittest.TestCase):
    def test_real_fit_isolation_and_selection(self):
        groups = np.repeat(study.DRIVERS, 12)
        X = pd.DataFrame({'driver': np.repeat(np.arange(1, 6), 12),
                          'signal': np.tile(np.arange(12), 5)})
        y = np.tile(np.repeat(study.LABELS, 4), 5)
        fits = []
        test = self

        class AuditedGB(GradientBoostingClassifier):
            def fit(self, X, y, sample_weight=None, monitor=None):
                self.drivers_seen = set(np.asarray(X)[:, 0].astype(int))
                test.assertIn(len(self.drivers_seen), (3, 4))
                fits.append(self.drivers_seen.copy())
                return super().fit(X, y, sample_weight=sample_weight, monitor=monitor)

            def predict(self, X):
                evaluated = set(np.asarray(X)[:, 0].astype(int))
                test.assertFalse(evaluated & self.drivers_seen)
                return super().predict(X)

        tiny = {'n_estimators': [2, 3], 'max_depth': [1], 'learning_rate': [0.1]}
        with patch.object(study, 'GradientBoostingClassifier', AuditedGB), \
                patch.object(study, 'N_CANDIDATES', 2), \
                patch.object(study, 'parameter_distributions', return_value=tiny), \
                contextlib.redirect_stdout(io.StringIO()):
            folds, selection, inner, predictions = study.evaluate(X, y, groups)
        self.assertEqual(sum(len(s) == 3 for s in fits), 40)
        self.assertEqual(sum(len(s) == 4 for s in fits), 5)
        self.assertEqual(len(inner), 40)
        self.assertEqual(len(selection), 10)
        self.assertEqual(len(predictions), 60)
        s, i, p = map(pd.DataFrame, (selection, inner, predictions))
        for outer, fold in enumerate(folds):
            driver = fold['driver']
            # All nine fits of this outer fold exclude its test driver.
            self.assertTrue(all(outer + 1 not in seen for seen in fits[outer*9:(outer+1)*9]))
            scores = i[i.held_out_driver == driver]
            self.assertEqual(set(scores.inner_val_driver), set(study.DRIVERS) - {driver})
            means = scores.groupby('candidate').macro_f1.mean()
            self.assertEqual(fold['selected_candidate'], means.idxmax())
            selected = s[(s.held_out_driver == driver) & s.selected]
            self.assertEqual(len(selected), 1)
            self.assertAlmostEqual(selected.iloc[0].mean_inner_macro_f1, means.max())
            pred = p[p.driver == driver]
            self.assertAlmostEqual(fold['macro_f1'], f1_score(pred.y_true, pred.y_pred,
                                   labels=study.LABELS, average='macro'))

    def test_plan_has_thirty_unique_fixed_candidates(self):
        a, b = study.candidates(), study.candidates()
        self.assertEqual(a, b)
        self.assertEqual(len(a), 30)
        self.assertEqual(len({json.dumps(c, sort_keys=True) for c in a}), 30)
        self.assertTrue(all(100 <= c['n_estimators'] <= 499 and
                            1 <= c['max_depth'] <= 5 and 0.01 <= c['learning_rate'] <= 0.2
                            for c in a))

    def test_import_does_not_read_data(self):
        code = ('import sys; from unittest.mock import patch; import pandas as pd; '
                f'sys.path.insert(0, {str(ROOT / "src")!r}); '
                'guard=patch.object(pd,"read_csv",side_effect=AssertionError("data read")); '
                'guard.start(); import gradient_boosting_random_search')
        subprocess.run([sys.executable, '-B', '-c', code], check=True, capture_output=True)

    def test_guard_blocks_final_test_input_before_open(self):
        code = ('import sys; from pathlib import Path; '
                f'sys.path.insert(0, {str(ROOT / "src")!r}); '
                'import gradient_boosting_random_search as s; s.install_data_guard(); '
                '(s.ROOT/"data/validation/D6validationdata50.csv").read_bytes()')
        result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Development-only workflow refused', result.stderr)


if __name__ == '__main__':
    unittest.main()
