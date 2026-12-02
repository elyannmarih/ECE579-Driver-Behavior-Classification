"""Independently verify final GB selection, frozen provenance and D6 metrics."""
import json
from datetime import datetime
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import final_test as base
import final_test_random_search as final
import gradient_boosting_random_search as gb


def verify():
    out = final.OUTPUT
    protocol = json.loads((out / 'frozen_protocol.json').read_text())
    plan = json.loads((out / 'search_manifest.json').read_text())
    assert protocol['manifest_sha256'] == base.digest(out / 'search_manifest.json')
    assert protocol['source_sha256_lf'] == final.sources()
    assert protocol['versions'] == base.versions()
    assert protocol['candidates'] == plan['candidates'] == gb.candidates()
    assert protocol['train_drivers'] == ['D1', 'D2', 'D3', 'D4', 'D5']
    assert protocol['n_train'] == 5316 and protocol['expected_fits'] == 151
    assert protocol['prior_d6_evaluation'] and not protocol['d6_used_for_selection']
    assert protocol['data_files_opened'] == sorted(protocol['input_sha256'])
    for path, expected in protocol['input_sha256'].items():
        assert base.digest(ROOT / path) == expected
    candidates = pd.read_csv(out / 'gb_selection.csv', keep_default_na=False)
    scores = pd.read_csv(out / 'gb_validation_scores.csv')
    assert len(candidates) == 30 and len(scores) == 150
    assert candidates.candidate.tolist() == list(range(30))
    for i, params in enumerate(gb.candidates()):
        row = candidates.iloc[i]
        for key, value in params.items():
            observed = row[key]
            if value is None:
                assert observed == ''
            elif isinstance(value, (float, int)):
                assert abs(float(observed)-value) < 1e-12
            else:
                assert observed == value
        folds = scores[scores.candidate == i]
        assert len(folds) == 5 and set(folds.validation_driver) == set(gb.DRIVERS)
        assert abs(folds.macro_f1.mean()-row.mean_macro_f1) < 1e-12
    best = int(np.argmax(candidates.mean_macro_f1))
    assert protocol['selected_candidate'] == best
    assert candidates.selected.sum() == 1 and candidates.iloc[best].selected
    assert protocol['selected_parameters'] == gb.candidates()[best]
    assert abs(protocol['selection_macro_f1']-candidates.iloc[best].mean_macro_f1) < 1e-12

    summary = json.loads((out / 'summary.json').read_text())
    started = json.loads((out / 'evaluation_started.json').read_text())
    assert summary['frozen_protocol_sha256'] == started['frozen_protocol_sha256'] == base.digest(out / 'frozen_protocol.json')
    assert datetime.fromisoformat(plan['created_at_utc']) < datetime.fromisoformat(protocol['frozen_at_utc']) < datetime.fromisoformat(started['started_at_utc']) <= datetime.fromisoformat(summary['evaluated_at_utc'])
    assert summary['test_input_sha256'] == base.digest(base.TEST_PATH)
    assert summary['n_test'] == 895 and summary['n_train'] == 5316
    assert summary['selected_parameters']['gradient_boosting'] == protocol['selected_parameters']
    pred = pd.read_csv(out / 'predictions.csv')
    archived = pd.read_csv(base.OUTPUT / 'predictions.csv')
    assert summary['archived_rf_predictions_sha256'] == base.digest(base.OUTPUT / 'predictions.csv')
    assert pred[['driver','row','y_true','random_forest']].equals(archived[['driver','row','y_true','random_forest']])
    assert len(pred) == 895 and pred.row.tolist() == list(range(895))
    per_class = pd.read_csv(out / 'per_class.csv')
    assert len(per_class) == 6
    for name in ['random_forest', 'gradient_boosting']:
        cm = np.zeros((3,3), dtype=int)
        for actual, guess in zip(pred.y_true, pred[name]):
            cm[gb.LABELS.index(actual),gb.LABELS.index(guess)] += 1
        saved = pd.read_csv(out / f'{name}_confusion_matrix.csv', index_col=0)
        assert np.array_equal(saved.to_numpy(),cm)
        tp, support, count = np.diag(cm), cm.sum(1), cm.sum(0)
        precision = np.divide(tp,count,out=np.zeros(3),where=count!=0)
        recall = tp/support
        f1 = 2*tp/(support+count)
        computed = dict(accuracy=tp.sum()/cm.sum(),precision=precision.mean(),recall=recall.mean(),macro_f1=f1.mean())
        for key,value in computed.items():
            assert abs(summary['metrics'][name][key]-value) < 1e-12
        for i,label in enumerate(gb.LABELS):
            row = per_class[(per_class.model==name)&(per_class.label==label)].iloc[0]
            assert row.support == support[i]
            for key,values in [('precision',precision),('recall',recall),('f1',f1)]:
                assert abs(row[key]-values[i]) < 1e-12

    # Replay predictions only, never retrain or select from D6.
    model_path = final.MODELS / 'gradient_boosting.pkl'
    assert base.digest(model_path) == protocol['model_sha256']
    with model_path.open('rb') as stream:
        model = pickle.load(stream)
    assert all(model.get_params()[k] == v for k,v in protocol['selected_parameters'].items())
    _, X, y = base.load_test()
    assert np.array_equal(y,pred.y_true)
    assert np.array_equal(model.predict(X),pred.gradient_boosting)
    print('Verified 30 candidates, 150 driver-validation scores, frozen hashes, 895 predictions, all metrics and per-class results; RF predictions unchanged.')


if __name__ == '__main__':
    verify()
