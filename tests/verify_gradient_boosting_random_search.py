"""Read-only, independent reconstruction of the 30-candidate GB experiment."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import randint, loguniform
from sklearn.model_selection import ParameterSampler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/gradient_boosting_random_search'
LABELS = ['NORMAL', 'DROWSY', 'AGGRESSIVE']
DRIVERS = [f'D{i}' for i in range(1, 6)]


def equal_parameter(actual, expected):
    if expected is None:
        return actual == '' or pd.isna(actual)
    if isinstance(expected, (int, float)):
        return bool(np.isclose(float(actual), expected, rtol=1e-12, atol=1e-14))
    return str(actual) == str(expected)


def verify():
    summary = json.loads((OUT / 'summary.json').read_text())
    manifest = json.loads((OUT / 'search_manifest.json').read_text())
    folds = pd.read_csv(OUT / 'lodo_folds.csv', keep_default_na=False)
    selection = pd.read_csv(OUT / 'hyperparameter_selection.csv', keep_default_na=False)
    inner = pd.read_csv(OUT / 'hyperparameter_inner_scores.csv', keep_default_na=False)
    predictions = pd.read_csv(OUT / 'predictions.csv')
    rf = json.loads((ROOT / 'results/random_forest/summary.json').read_text())
    rf_predictions = pd.read_csv(ROOT / 'results/random_forest/predictions.csv')
    assert summary['n_candidates'] == rf['n_iter'] == 30
    assert summary['d6_used'] is False and manifest['d6_used'] is False
    assert summary['class_order'] == LABELS and summary['drivers'] == DRIVERS
    assert summary['sklearn_version'] == rf['sklearn_version']
    assert summary['n_features'] == 45 and summary['rf_features_equivalent'] is True
    assert len(folds) == 5 and len(predictions) == summary['n_windows'] == 5316
    assert len(selection) == 150 and len(inner) == 600
    assert set(folds.driver) == set(predictions.driver) == set(DRIVERS)
    assert summary['manifest_sha256'] == hashlib.sha256((OUT / 'search_manifest.json').read_bytes()).hexdigest()
    for filename, expected in summary['source_sha256_lf'].items():
        assert hashlib.sha256((ROOT / filename).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == expected
    assert summary['input_sha256'] == rf['input_sha256']
    allowed = sorted(f'data/train/{d}traindata50.csv' for d in DRIVERS)
    assert sorted(summary['input_sha256']) == summary['data_files_opened'] == allowed
    for filename, expected in summary['input_sha256'].items():
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected
    distributions = dict(n_estimators=randint(100, 500), learning_rate=loguniform(0.01, 0.2),
                         max_depth=randint(1, 6), min_samples_split=randint(2, 10),
                         min_samples_leaf=randint(1, 5), max_features=[None, 'sqrt', 'log2', 0.5],
                         subsample=[0.7, 0.85, 1.0])
    candidates = list(ParameterSampler(distributions, n_iter=30, random_state=42))
    assert candidates == manifest['candidates'] == summary['candidates']
    total = np.zeros((3, 3), dtype=int)
    all_metrics = []
    for driver in DRIVERS:
        pred = predictions[predictions.driver == driver]
        rf_pred = rf_predictions[rf_predictions.driver == driver]
        raw = pd.read_csv(ROOT / f'data/train/{driver}traindata50.csv', usecols=['label'])
        assert pred.row.tolist() == list(range(len(raw))) == rf_pred.row.tolist()
        assert pred.y_true.tolist() == raw.label.str.strip().str.upper().tolist() == rf_pred.y_true.tolist()
        assert set(pred.y_pred).issubset(LABELS)
        cm = np.zeros((3, 3), dtype=int)
        for truth, prediction in zip(pred.y_true, pred.y_pred):
            cm[LABELS.index(truth), LABELS.index(prediction)] += 1
        total += cm
        tp = np.diag(cm)
        precision = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) != 0)
        recall = tp / cm.sum(1)
        f1 = 2 * tp / (cm.sum(0) + cm.sum(1))
        metrics = dict(accuracy=tp.sum()/cm.sum(), precision=precision.mean(),
                       recall=recall.mean(), macro_f1=f1.mean())
        all_metrics.append(metrics)
        fold = folds[folds.driver == driver].iloc[0]
        assert fold.n_test == len(pred) and fold.n_train == 5316 - len(pred)
        for metric, value in metrics.items():
            assert abs(fold[metric] - value) < 1e-12, (driver, metric)
        for label, value in zip(LABELS, f1):
            assert abs(fold['f1_' + label.lower()] - value) < 1e-12
        selected = selection[selection.held_out_driver == driver].sort_values('candidate')
        scores = inner[inner.held_out_driver == driver]
        assert selected.candidate.tolist() == list(range(30))
        assert len(scores) == 120 and set(scores.inner_val_driver) == set(DRIVERS) - {driver}
        for number, params in enumerate(candidates):
            row = selected[selected.candidate == number].iloc[0]
            candidate_scores = scores[scores.candidate == number]
            assert len(candidate_scores) == 4
            assert set(candidate_scores.inner_val_driver) == set(DRIVERS) - {driver}
            assert abs(candidate_scores.macro_f1.mean() - row.mean_inner_macro_f1) < 1e-12
            for name, expected in params.items():
                assert equal_parameter(row[name], expected), (driver, number, name)
                assert all(equal_parameter(actual, expected) for actual in candidate_scores[name])
        winner = selected.iloc[np.argmax(selected.mean_inner_macro_f1.to_numpy())]
        assert selected.selected.sum() == 1 and bool(winner.selected)
        assert fold.selected_candidate == winner.candidate
        assert abs(fold.inner_macro_f1 - winner.mean_inner_macro_f1) < 1e-12
        for name, expected in candidates[int(winner.candidate)].items():
            assert equal_parameter(fold[name], expected)
    cm_file = pd.read_csv(OUT / 'confusion_matrix.csv', index_col=0)
    assert cm_file.index.tolist() == ['Actual ' + c for c in LABELS]
    assert cm_file.columns.tolist() == ['Predicted ' + c for c in LABELS]
    np.testing.assert_array_equal(total, cm_file.to_numpy())
    assert total.sum(1).tolist() == [2272, 1636, 1408]
    frame = pd.DataFrame(all_metrics)
    for metric in frame.columns:
        assert abs(frame[metric].mean() - summary[metric + '_mean']) < 1e-12
        assert abs(frame[metric].std(ddof=1) - summary[metric + '_std']) < 1e-12
    result = dict(verified=True, predictions_checked=5316, inner_scores_checked=600,
                  candidate_records_checked=150, same_rf_inputs_and_test_rows=True,
                  development_files_only=True, macro_f1_mean=summary['macro_f1_mean'],
                  macro_f1_std=summary['macro_f1_std'], accuracy_mean=summary['accuracy_mean'],
                  confusion_matrix=total.tolist())
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    verify()
