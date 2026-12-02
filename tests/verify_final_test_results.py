"""Read-only verification of frozen selection and final D6 predictions."""
import argparse
import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/final_test'
LABELS = ['NORMAL', 'DROWSY', 'AGGRESSIVE']
DRIVERS = {f'D{i}' for i in range(1, 6)}


def sha(path, source=False):
    content = Path(path).read_bytes()
    return hashlib.sha256(content.replace(b'\r\n', b'\n') if source else content).hexdigest()


def verify_selection():
    frozen = json.loads((OUTPUT / 'frozen_protocol.json').read_text())
    assert frozen['train_drivers'] == sorted(DRIVERS)
    assert frozen['n_train'] == 5316 and frozen['test_driver'] == 'D6'
    assert frozen['d6_loaded_during_training'] is False
    assert frozen['class_order'] == LABELS
    assert frozen['window_samples'] == 50 and frozen['channels'] == 9
    assert frozen['rf_candidates'] == 30
    assert frozen['gb_grid'] == dict(n_estimators=[100, 200, 300], learning_rate=[.05, .1])
    assert frozen['actual_fits'] == dict(random_forest=151, gradient_boosting=11)
    assert set(frozen['input_sha256']) == {f'data/train/{d}traindata50.csv' for d in DRIVERS}
    for file, expected in frozen['input_sha256'].items():
        assert sha(ROOT / file) == expected
    for file, expected in frozen['source_sha256_lf'].items():
        assert sha(ROOT / 'src' / file, source=True) == expected
    for name, expected in frozen['model_sha256'].items():
        assert sha(ROOT / 'data/final_models' / f'{name}.pkl') == expected

    rf = pd.read_csv(OUTPUT / 'rf_selection.csv', keep_default_na=False).sort_values('candidate')
    scores = pd.read_csv(OUTPUT / 'rf_validation_scores.csv')
    assert len(rf) == 30 and len(scores) == 150
    assert rf.candidate.tolist() == list(range(30))
    for candidate in range(30):
        row = scores[scores.candidate == candidate]
        assert len(row) == 5 and set(row.validation_driver) == DRIVERS
        assert abs(row.macro_f1.mean() - rf.iloc[candidate].mean_macro_f1) < 1e-12
    winner = rf.iloc[np.argmax(rf.mean_macro_f1.to_numpy())]
    assert rf.selected.sum() == 1 and bool(winner.selected)
    for key, value in frozen['selected_parameters']['random_forest'].items():
        actual = winner[key]
        assert (value is None and actual == '') or str(actual) == str(value), (key, actual, value)
    assert abs(winner.mean_macro_f1 - frozen['selection_scores']['random_forest']) < 1e-12

    gb = pd.read_csv(OUTPUT / 'gb_selection.csv')
    scores = pd.read_csv(OUTPUT / 'gb_validation_scores.csv')
    assert len(gb) == 6 and len(scores) == 30
    assert {(int(r.n_estimators), r.learning_rate) for r in gb.itertuples()} == {(n, rate) for n in [100, 200, 300] for rate in [.05, .1]}
    for row in gb.itertuples():
        values = scores[(scores.n_estimators == row.n_estimators) & (scores.learning_rate == row.learning_rate)]
        assert len(values) == 5 and set(values.inner_val_driver) == {1, 2, 3, 4, 5}
        assert abs(values.macro_f1.mean() - row.inner_macro_f1) < 1e-12
    winner = gb.sort_values(['inner_macro_f1', 'n_estimators', 'learning_rate'], ascending=[False, True, True]).iloc[0]
    assert gb.selected.sum() == 1 and bool(winner.selected)
    assert frozen['selected_parameters']['gradient_boosting'] == dict(n_estimators=int(winner.n_estimators), learning_rate=float(winner.learning_rate))
    assert abs(winner.inner_macro_f1 - frozen['selection_scores']['gradient_boosting']) < 1e-12
    return frozen


def window_hashes(path):
    frame = pd.read_csv(path)
    hashes = []
    for raw in frame.data:
        samples = np.array([line.split() for line in ast.literal_eval(raw)], dtype=np.float64)
        assert samples.shape == (50, 9) and np.isfinite(samples).all()
        hashes.append(hashlib.sha256(samples.tobytes()).hexdigest())
    return frame, hashes


def verify_test(frozen):
    summary = json.loads((OUTPUT / 'summary.json').read_text())
    started = json.loads((OUTPUT / 'evaluation_started.json').read_text())
    assert summary['frozen_protocol_sha256'] == started['frozen_protocol_sha256'] == sha(OUTPUT / 'frozen_protocol.json')
    assert datetime.fromisoformat(frozen['frozen_at_utc']) <= datetime.fromisoformat(started['started_at_utc']) <= datetime.fromisoformat(summary['evaluated_at_utc'])
    assert summary['selected_parameters'] == frozen['selected_parameters']
    assert summary['test_input_sha256'] == sha(ROOT / 'data/validation/D6validationdata50.csv')
    assert summary['n_train'] == 5316 and summary['n_test'] == 895 and summary['class_order'] == LABELS
    source, test_hashes = window_hashes(ROOT / 'data/validation/D6validationdata50.csv')
    train_hashes = set()
    train_count = 0
    for driver in sorted(DRIVERS):
        frame, hashes = window_hashes(ROOT / f'data/train/{driver}traindata50.csv')
        train_count += len(frame)
        train_hashes.update(hashes)
    assert train_count == 5316
    assert not (set(test_hashes) & train_hashes), 'Identical sensor windows found in train and D6.'
    pred = pd.read_csv(OUTPUT / 'predictions.csv')
    assert len(pred) == len(source) == 895 and set(pred.driver) == {'D6'}
    assert pred.row.tolist() == list(range(895))
    assert pred.y_true.tolist() == source.label.str.strip().str.upper().tolist()
    assert summary['class_counts'] == {label: int((pred.y_true == label).sum()) for label in LABELS}
    per_class = pd.read_csv(OUTPUT / 'per_class.csv')
    assert len(per_class) == 6
    checked = {}
    for model in ['random_forest', 'gradient_boosting']:
        assert set(pred[model]).issubset(LABELS)
        cm = np.zeros((3, 3), dtype=int)
        for actual, guess in zip(pred.y_true, pred[model]):
            cm[LABELS.index(actual), LABELS.index(guess)] += 1
        stored = pd.read_csv(OUTPUT / f'{model}_confusion_matrix.csv', index_col=0)
        assert stored.index.tolist() == ['Actual ' + label for label in LABELS]
        assert stored.columns.tolist() == ['Predicted ' + label for label in LABELS]
        assert np.array_equal(cm, stored.to_numpy()) and cm.sum() == 895
        tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
        precision = np.divide(tp, predicted, out=np.zeros(3), where=predicted != 0)
        recall = tp / support
        f1 = np.divide(2 * tp, support + predicted, out=np.zeros(3), where=support + predicted != 0)
        metrics = dict(accuracy=float(tp.sum()/895), precision=float(precision.mean()), recall=float(recall.mean()), macro_f1=float(f1.mean()))
        for name, value in metrics.items():
            assert abs(value - summary['metrics'][model][name]) < 1e-12, (model, name)
        for i, label in enumerate(LABELS):
            row = per_class[(per_class.model == model) & (per_class.label == label)]
            assert len(row) == 1
            assert row.iloc[0].support == support[i]
            for key, values in [('precision', precision), ('recall', recall), ('f1', f1)]:
                assert abs(row.iloc[0][key] - values[i]) < 1e-12
            assert abs(f1[i] - summary['metrics'][model]['f1_' + label.lower()]) < 1e-12
        checked[model] = dict(metrics=metrics, confusion_matrix=cm.tolist())
    return dict(verified=True, test_windows=895, training_windows=5316,
                exact_train_test_window_duplicates=0, duplicated_windows_within_d6=len(test_hashes)-len(set(test_hashes)),
                models=checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection-only', action='store_true', help='Check frozen training outputs without reading D6.')
    args = parser.parse_args()
    frozen = verify_selection()
    result = dict(selection_verified=True, d6_read=False, selected_parameters=frozen['selected_parameters']) if args.selection_only else verify_test(frozen)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
