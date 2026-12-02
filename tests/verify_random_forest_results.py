"""Independent reconstruction of saved RF outputs; does not train or load D6."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / 'results/random_forest'
summary = json.loads((out / 'summary.json').read_text())
folds = pd.read_csv(out / 'lodo_folds.csv')
pred = pd.read_csv(out / 'predictions.csv')
selection = pd.read_csv(out / 'hyperparameter_selection.csv', keep_default_na=False)
inner = pd.read_csv(out / 'hyperparameter_inner_scores.csv', keep_default_na=False)
labels = ['NORMAL', 'DROWSY', 'AGGRESSIVE']
drivers = {f'D{i}' for i in range(1, 6)}
assert len(pred) == 5316 and set(pred.driver) == drivers
assert len(folds) == 5 and set(folds.driver) == drivers
assert len(selection) == 150 and len(inner) == 600
assert summary['d6_used'] is False and summary['class_order'] == labels
total = np.zeros((3, 3), dtype=int)
metrics = []
params = ['class_weight', 'max_depth', 'max_features', 'min_samples_leaf', 'min_samples_split', 'n_estimators']
reference = None
for driver in sorted(drivers):
    p = pred[pred.driver == driver]
    raw = pd.read_csv(root / f'data/train/{driver}traindata50.csv', usecols=['label'])
    assert p.row.tolist() == list(range(len(raw)))
    assert p.y_true.tolist() == raw.label.str.strip().str.upper().tolist()
    assert set(p.y_pred).issubset(labels)
    cm = np.zeros((3, 3), dtype=int)
    for actual, predicted in zip(p.y_true, p.y_pred):
        cm[labels.index(actual), labels.index(predicted)] += 1
    total += cm
    tp = np.diag(cm)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) != 0)
    recall = tp / cm.sum(1)
    f1 = np.divide(2 * tp, cm.sum(0) + cm.sum(1), out=np.zeros(3), where=(cm.sum(0) + cm.sum(1)) != 0)
    values = dict(accuracy=tp.sum()/cm.sum(), precision=precision.mean(), recall=recall.mean(), macro_f1=f1.mean())
    saved = folds[folds.driver == driver].iloc[0]
    assert saved.n_test == len(p) and saved.n_train == 5316 - len(p)
    for metric, value in values.items():
        assert abs(value - saved[metric]) < 1e-12, (driver, metric)
    for label, value in zip(labels, f1):
        assert abs(value - saved['f1_' + label.lower()]) < 1e-12
    metrics.append(values)
    s = selection[selection.held_out_driver == driver].sort_values('candidate')
    i = inner[inner.held_out_driver == driver]
    assert set(i.inner_val_driver) == drivers - {driver}
    assert len(i) == 120 and len(s) == 30
    for candidate in range(30):
        c = i[i.candidate == candidate]
        assert len(c) == 4 and set(c.inner_val_driver) == drivers - {driver}
        row = s[s.candidate == candidate].iloc[0]
        assert abs(c.macro_f1.mean() - row.mean_inner_macro_f1) < 1e-12
        for param in params:
            assert all(c[param] == row[param])
    assert s.selected.sum() == 1
    best = s.iloc[np.argmax(s.mean_inner_macro_f1.to_numpy())]
    assert bool(best.selected)
    assert abs(saved.inner_macro_f1 - best.mean_inner_macro_f1) < 1e-12
    for param in params:
        a, b = saved[param], best[param]
        assert (pd.isna(a) and b == '') or str(a) == str(b), (driver, param, a, b)
    candidate_list = s[params].to_dict('records')
    if reference is None:
        reference = candidate_list
    else:
        assert reference == candidate_list
recalculated = pd.DataFrame(metrics)
for metric in recalculated.columns:
    assert abs(recalculated[metric].mean() - summary[metric + '_mean']) < 1e-12
    assert abs(recalculated[metric].std(ddof=1) - summary[metric + '_std']) < 1e-12
saved_cm = pd.read_csv(out / 'confusion_matrix.csv', index_col=0)
assert saved_cm.index.tolist() == ['Actual ' + label for label in labels]
assert saved_cm.columns.tolist() == ['Predicted ' + label for label in labels]
assert np.array_equal(total, saved_cm.values)
assert total.sum(1).tolist() == [2272, 1636, 1408]
assert set(summary['input_sha256']) == {f'data/train/{driver}traindata50.csv' for driver in drivers}
for filename, digest in summary['input_sha256'].items():
    assert 'validation' not in filename and 'D6' not in filename
    assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest
source = (root / 'src/random_forest.py').read_bytes().replace(b'\r\n', b'\n')
assert hashlib.sha256(source).hexdigest() == summary['source_sha256_lf']
result = {'verified': True, 'predictions_checked': len(pred), 'inner_scores_checked': len(inner), 'candidate_records_checked': len(selection), 'confusion_matrix': total.tolist(), 'pooled_recall': (np.diag(total)/total.sum(1)).tolist(), 'accuracy_mean': summary['accuracy_mean'], 'accuracy_std': summary['accuracy_std'], 'macro_f1_mean': summary['macro_f1_mean'], 'macro_f1_std': summary['macro_f1_std']}
print(json.dumps(result, indent=2))
