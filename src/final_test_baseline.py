"""Score the training-majority reference using archived final-test labels."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['NORMAL', 'DROWSY', 'AGGRESSIVE']


def score_majority(training_counts, test_labels):
    counts = np.asarray(training_counts)
    if counts.shape != (3,) or (counts < 0).any() or not counts.sum():
        raise ValueError('Expected three nonnegative training counts.')
    label = CLASSES[int(np.argmax(counts))]
    if not len(test_labels) or not set(test_labels).issubset(CLASSES):
        raise ValueError('Expected nonempty known final labels.')
    cm = np.zeros((3, 3), dtype=int)
    for actual in test_labels:
        cm[CLASSES.index(actual), CLASSES.index(label)] += 1
    tp = np.diag(cm)
    denominator = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2*tp, denominator, out=np.zeros(3), where=denominator != 0)
    return label, cm, dict(accuracy=float(tp.sum()/cm.sum()), macro_f1=float(f1.mean()))


def main():
    training_file = ROOT / 'results/random_forest/confusion_matrix.csv'
    test_file = ROOT / 'results/final_test/predictions.csv'
    training = pd.read_csv(training_file, index_col=0)
    assert training.index.tolist() == ['Actual '+c for c in CLASSES]
    assert training.columns.tolist() == ['Predicted '+c for c in CLASSES]
    counts = training.to_numpy().sum(1)
    test = pd.read_csv(test_file)
    assert counts.sum() == 5316 and len(test) == 895 and set(test.driver) == {'D6'}
    label, cm, metrics = score_majority(counts, test.y_true)
    result = dict(model='Training-majority baseline', predicted_class=label,
                  selected_from='D1-D5 class counts only', n_train=int(counts.sum()),
                  n_test=len(test), class_order=CLASSES, training_class_counts=counts.tolist(),
                  metrics=metrics, test_predictions_rerun=False,
                  description='Added reference computed from archived D6 labels; RF and GB predictions unchanged.',
                  input_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (training_file,test_file)})
    out = ROOT / 'results/final_test_baseline'
    out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    pd.DataFrame(cm,index=['Actual '+c for c in CLASSES],
                 columns=['Predicted '+c for c in CLASSES]).to_csv(out/'confusion_matrix.csv')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()

