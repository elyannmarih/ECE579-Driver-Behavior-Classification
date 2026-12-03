"""Check the current GB error example against saved predictions and source features."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import gradient_boosting_random_search as gb
import gradient_boosting_window_sensitivity as study


def main():
    sys.addaudithook(study.reject_test_access)
    out = gb.OUTPUT / 'error_analysis'
    evidence = json.loads((out / 'selected_examples.json').read_text())
    assert evidence['candidate_count'] == 30 and evidence['new_model_fits'] == 0
    assert not evidence['d6_accessed'] and evidence['training_drivers'] == ['D1','D2','D3','D4']
    assert evidence['source_sha256_lf'] == gb.source_digest(ROOT/'src/gradient_boosting_error_analysis.py')
    for name, digest in evidence['reference_sha256'].items():
        assert gb.digest(gb.OUTPUT/name) == digest
    X, y, groups, _ = gb.load_development()
    pred = pd.read_csv(gb.OUTPUT / 'predictions.csv')
    d5 = pred[pred.driver == 'D5'].reset_index(drop=True)
    pd.testing.assert_frame_equal(d5, pd.read_csv(out/'d5_predictions.csv'))
    frame = X.loc[groups == 'D5'].reset_index(drop=True)
    train = X.loc[groups != 'D5']
    assert evidence['training_windows'] == len(train) == 4256
    examples = evidence['examples']
    errors = d5.index[(d5.y_true == 'DROWSY') & (d5.y_pred == 'AGGRESSIVE')].tolist()
    assert len(errors) == evidence['drowsy_to_aggressive_count']
    assert examples[0]['row'] == errors[0]
    metadata = pd.read_csv(ROOT/'data/window_sensitivity/windows_5s_metadata.csv')
    meta = metadata[metadata.driver == 5].reset_index(drop=True)
    assert meta.label.tolist() == d5.y_true.tolist()
    scales = train.std(ddof=0).replace(0, 1)
    distances = np.linalg.norm(((frame-frame.iloc[errors[0]])/scales).to_numpy(),axis=1)/np.sqrt(45)
    public_features = pd.read_csv(out/'example_features.csv')
    for i, e in enumerate(examples):
        row = e['row']
        assert e['session'] == meta.iloc[row].session
        assert e['actual_label'] == d5.iloc[row].y_true
        assert e['predicted_label'] == d5.iloc[row].y_pred
        np.testing.assert_allclose([e['features'][f] for f in X.columns],frame.iloc[row],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(public_features.iloc[i][X.columns].astype(float),frame.iloc[row],rtol=1e-12,atol=1e-12)
        assert abs(e['standardized_rms_distance']-distances[row]) < 1e-12
        if i:
            allowed = (d5.y_true == e['actual_label']) & (d5.y_pred == e['actual_label'])
            allowed &= meta.session.str.endswith('-'+evidence['road_type'])
            pool = np.flatnonzero(allowed)
            assert row == pool[np.argmin(distances[pool])]
    tail = train.ch4_mean <= frame.iloc[errors[0]].ch4_mean
    for label in gb.LABELS:
        count = int(np.sum(tail.to_numpy() & (y[groups != 'D5'] == label)))
        assert count == evidence['training_lateral_mean_leq_error'][label]
    fold = pd.read_csv(gb.OUTPUT/'lodo_folds.csv').query("driver == 'D5'").iloc[0]
    assert evidence['selected_candidate'] == fold.selected_candidate
    assert evidence['parameters'] == gb.candidates()[int(fold.selected_candidate)]
    result = dict(verified=True,reference_predictions_checked=len(d5),example_rows=[e['row'] for e in examples],
                  feature_values_checked=135,nearest_comparators_verified=True,training_tail_counts_verified=True,
                  candidate_count=30,new_model_fits=0,d6_accessed=False)
    study.write_json(out/'verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
