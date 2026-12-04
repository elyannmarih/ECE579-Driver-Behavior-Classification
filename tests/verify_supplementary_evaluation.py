"""Read-only reconstruction of published supplementary scores and source hashes."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import supplementary_evaluation as study


def main():
    out = study.OUTPUT
    recovery = study.json_read(out / 'recovery.json')
    protocol = study.json_read(out / 'analysis_protocol.json')
    assert study.final.digest(out / 'probabilities.csv') == recovery['probabilities_sha256'] == protocol['probabilities_sha256']
    assert study.final.digest(ROOT / 'src/supplementary_evaluation.py', source=True) == protocol['source_sha256_lf']
    for path, expected in recovery['original_result_sha256'].items():
        assert study.final.digest(ROOT / path) == expected, path
    for path, expected in recovery['input_sha256'].items():
        assert study.final.digest(ROOT / path) == expected, path
    data = pd.read_csv(out / 'probabilities.csv', float_precision='round_trip')
    assert len(data) == 2*(5316+895)
    assert not data.duplicated(['model', 'driver', 'row']).any()
    assert set(data) == {'model', 'driver', 'row', 'session', 'y_true', 'y_pred', *[f'p_{c}' for c in study.LABELS]}
    metrics = pd.read_csv(out / 'probability_metrics.csv')
    assert len(metrics) == 36
    intervals = pd.read_csv(out / 'macro_f1_intervals.csv')
    assert len(intervals) == 36
    curves = pd.read_csv(out / 'curve_points.csv')
    for (driver, name), part in data.groupby(['driver', 'model']):
        part = part.sort_values('row')
        if driver == 'D6':
            ref = pd.read_csv(ROOT / 'results/final_test_random_search/predictions.csv')
            predicted = ref[name]
        else:
            ref = pd.read_csv(study.SOURCES[name] / 'predictions.csv')
            ref = ref[ref.driver == driver].sort_values('row')
            predicted = ref.y_pred
        np.testing.assert_array_equal(part[['row', 'y_true']], ref[['row', 'y_true']])
        np.testing.assert_array_equal(part.y_pred, predicted)
        p = part[[f'p_{c}' for c in study.LABELS]].to_numpy()
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12)
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        for label in study.LABELS:
            truth = (part.y_true == label).astype(int)
            row = metrics[(metrics.driver == driver) & (metrics.model == name) & (metrics.label == label)].iloc[0]
            np.testing.assert_allclose([row.roc_auc, row.average_precision],
                                      [roc_auc_score(truth, part[f'p_{label}']), average_precision_score(truth, part[f'p_{label}'])], atol=1e-14)
            c = curves[(curves.driver == driver) & (curves.model == name) & (curves.label == label)]
            roc = c[c.curve == 'roc'].sort_values('point')
            pr = c[c.curve == 'precision_recall'].sort_values('point')
            np.testing.assert_allclose(np.trapezoid(roc.y, roc.x), row.roc_auc, atol=1e-14)
            np.testing.assert_allclose(-np.sum(np.diff(pr.x)*pr.y.to_numpy()[:-1]), row.average_precision, atol=1e-14)
        rows = intervals[(intervals.driver == driver) & (intervals.model == name)]
        assert set(rows.block_windows) == set(study.BLOCKS)
        np.testing.assert_allclose(rows.macro_f1, f1_score(part.y_true, part.y_pred, labels=study.LABELS, average='macro'), atol=1e-14)
        assert ((rows.lower_95 >= 0) & (rows.upper_95 <= 1) & (rows.lower_95 <= rows.upper_95)).all()
    macro = pd.read_csv(out / 'macro_probability_metrics.csv')
    summary = pd.read_csv(out / 'summary_metrics.csv')
    for name, display in study.NAMES.items():
        m = metrics[metrics.model == name].groupby('driver')[['roc_auc', 'average_precision']].mean()
        actual = macro[macro.model == name].set_index('driver').sort_index()[['roc_auc', 'average_precision']]
        np.testing.assert_allclose(m.sort_index(), actual, atol=1e-14)
        s = summary[summary.model == display].iloc[0]
        np.testing.assert_allclose([s.development_roc_auc_mean, s.development_ap_mean], m.loc[study.DRIVERS].mean(), atol=1e-14)
        np.testing.assert_allclose([s.d6_macro_roc_auc, s.d6_macro_ap], m.loc['D6'], atol=1e-14)
    print(json.dumps(dict(verified=True, prediction_rows=len(data), class_metric_rows=len(metrics),
                          interval_rows=len(intervals), original_results_unchanged=True), indent=2))


if __name__ == '__main__':
    main()
