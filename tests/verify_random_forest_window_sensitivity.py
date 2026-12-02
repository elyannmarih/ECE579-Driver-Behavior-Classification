"""Reconstruct RF sensitivity metrics and selections without training or D6 access."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import random_forest_window_sensitivity as study
import random_forest as rf
import window_sensitivity as ws


def main():
    sys.addaudithook(study.reject_test_access)
    out = study.OUTPUT
    protocol = json.loads((out / 'protocol.json').read_text())
    summary = json.loads((out / 'summary.json').read_text())
    comparison = pd.read_csv(out / 'comparison_table.csv').set_index('window_seconds')
    assert protocol['d6_used'] is False and summary['d6_used'] is False
    assert protocol['drivers'] == rf.TRAIN_DRIVERS
    assert protocol['feature_names'] == rf.FEATURE_NAMES
    for name, digest in protocol['source_sha256_lf'].items():
        assert rf.file_hash(ROOT / name, True) == digest
    for name, digest in protocol['reference_sha256'].items():
        assert rf.file_hash(ROOT / 'results/random_forest' / name) == digest
    found = ws.find_accelerometer_files(ws.dataset_roots())
    raw = {f'D{driver}/{session}/RAW_ACCELEROMETERS.txt': rf.file_hash(path)
           for (driver, session), path in found.items()}
    assert raw == protocol['raw_sha256']
    windows, _ = ws.prepare_dataset()
    candidates = list(ParameterSampler(rf.parameter_distributions(), n_iter=30, random_state=42))
    normalized = lambda x: '' if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)
    class_rows, checked, score_count = [], 0, 0
    totals = {2: 13308, 5: 5316, 7: 3791}
    all_folds = []
    for seconds in (2, 5, 7):
        folder = out / f'{seconds}s'
        pred = pd.read_csv(folder / 'predictions.csv')
        folds = pd.read_csv(folder / 'lodo_folds.csv')
        selection = pd.read_csv(folder / 'hyperparameter_selection.csv', keep_default_na=False)
        inner = pd.read_csv(folder / 'hyperparameter_inner_scores.csv', keep_default_na=False)
        assert len(pred) == totals[seconds] == comparison.loc[seconds, 'n_windows']
        assert set(pred.driver) == set(rf.TRAIN_DRIVERS) and len(folds) == 5
        assert len(selection) == 150 and len(inner) == 600
        total_cm = np.zeros((3, 3), dtype=int)
        metrics = []
        for driver in rf.TRAIN_DRIVERS:
            p = pred[pred.driver == driver]
            mask = windows[seconds]['driver'] == int(driver[1])
            assert p.row.tolist() == list(range(mask.sum()))
            assert p.y_true.tolist() == windows[seconds]['label'][mask].tolist()
            assert set(p.y_pred).issubset(rf.CLASSES)
            cm = np.zeros((3, 3), dtype=int)
            for a, b in zip(p.y_true, p.y_pred):
                cm[rf.CLASSES.index(a), rf.CLASSES.index(b)] += 1
            total_cm += cm
            tp = np.diag(cm)
            precision = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0)!=0)
            recall = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1)!=0)
            f1 = np.divide(2*tp, cm.sum(0)+cm.sum(1), out=np.zeros(3), where=(cm.sum(0)+cm.sum(1))!=0)
            values = dict(accuracy=tp.sum()/cm.sum(), precision=precision.mean(),
                          recall=recall.mean(), macro_f1=f1.mean())
            saved = folds[folds.driver == driver].iloc[0]
            assert saved.n_train == len(pred)-len(p) and saved.n_test == len(p)
            for name, value in values.items():
                assert abs(saved[name]-value) < 1e-12
            metrics.append(values)
            for i, label in enumerate(rf.CLASSES):
                assert abs(saved['f1_'+label.lower()]-f1[i]) < 1e-12
                class_rows.append(dict(window_seconds=seconds, driver=driver, label=label,
                    support=int(cm.sum(1)[i]), precision=precision[i], recall=recall[i], f1=f1[i]))
            s = selection[selection.held_out_driver == driver].sort_values('candidate')
            ins = inner[inner.held_out_driver == driver]
            for candidate, params in enumerate(candidates):
                c = ins[ins.candidate == candidate]
                assert len(c) == 4 and set(c.inner_val_driver) == set(rf.TRAIN_DRIVERS)-{driver}
                row = s[s.candidate == candidate].iloc[0]
                assert abs(c.macro_f1.mean()-row.mean_inner_macro_f1) < 1e-12
                for key, value in params.items():
                    assert normalized(row[key]) == normalized(value), (seconds, driver, key)
                    assert all(normalized(v) == normalized(value) for v in c[key])
            assert s.selected.sum() == 1
            best = s.iloc[np.argmax(s.mean_inner_macro_f1.to_numpy())]
            assert bool(best.selected) and abs(saved.inner_macro_f1-best.mean_inner_macro_f1) < 1e-12
            for key in candidates[0]:
                assert normalized(saved[key]) == normalized(best[key])
        cm_saved = pd.read_csv(folder / 'confusion_matrix.csv', index_col=0)
        assert cm_saved.index.tolist() == ['Actual '+c for c in rf.CLASSES]
        assert cm_saved.columns.tolist() == ['Predicted '+c for c in rf.CLASSES]
        np.testing.assert_array_equal(total_cm, cm_saved.to_numpy())
        calculated = pd.DataFrame(metrics)
        recorded = next(r for r in summary['results'] if r['window_seconds'] == seconds)
        for metric in calculated:
            for suffix, value in [('mean', calculated[metric].mean()), ('std', calculated[metric].std(ddof=1))]:
                assert abs(value-comparison.loc[seconds, metric+'_'+suffix]) < 1e-12
                assert abs(value-recorded[metric+'_'+suffix]) < 1e-12
        if seconds == 5:
            for name in study.FILES:
                assert rf.file_hash(folder / name) == protocol['reference_sha256'][name]
        folds['window_seconds'] = seconds
        all_folds.append(folds)
        checked += len(pred)
        score_count += len(inner)
    combined = pd.concat(all_folds, ignore_index=True)
    pd.testing.assert_frame_equal(combined, pd.read_csv(out / 'per_driver_results.csv'))
    delta = pd.read_csv(out / 'paired_differences.csv')
    base = combined[combined.window_seconds == 5].set_index('driver').macro_f1
    for r in delta.itertuples():
        v = combined[(combined.window_seconds == r.window_seconds) & (combined.driver == r.driver)].iloc[0].macro_f1
        assert abs(v-base[r.driver]-r.macro_f1_minus_5s) < 1e-12
    assert len(delta) == 10
    counts = pd.read_csv(out / 'session_window_counts.csv')
    gb_counts = pd.read_csv(ROOT / 'results/gradient_boosting/window_sensitivity/session_window_counts.csv')
    columns = ['window_seconds', 'driver', 'session', 'label', 'n_rows', 'n_windows', 'n_discarded', 'window_samples']
    pd.testing.assert_frame_equal(counts[columns].sort_values(columns[:3]).reset_index(drop=True),
                                 gb_counts[columns].sort_values(columns[:3]).reset_index(drop=True))
    pd.DataFrame(class_rows).to_csv(out / 'per_class_metrics.csv', index=False)
    # The shared hardware helper also reports its original GB settings.
    # Keep only actual environment fields; RF settings are in protocol.json.
    environment = json.loads((out / 'environment.json').read_text())
    environment = {key: value for key, value in environment.items() if key in (
        'python_version', 'numpy_version', 'pandas_version', 'sklearn_version',
        'platform', 'cpu', 'cpu_count', 'git_commit')}
    (out / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    result = {'verified': True, 'd6_accessed': False, 'predictions_checked': checked,
              'inner_scores_checked': score_count, 'candidate_records_checked': 450,
              'five_second_reference_byte_identical': True, 'raw_files_checked': len(raw),
              'session_counts_match_gb': True}
    (out / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
