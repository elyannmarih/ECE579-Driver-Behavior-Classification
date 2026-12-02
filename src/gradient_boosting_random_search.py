"""Thirty-candidate GB search with nested driver validation on D1-D5 only.

The search space and seed are fixed before evaluation. Existing GB and D6
artifacts are not overwritten. RF's verified 30-candidate results can be reused.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import parallel_backend
from scipy.stats import randint, loguniform
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score, make_scorer
from sklearn.model_selection import LeaveOneGroupOut, ParameterSampler, RandomizedSearchCV

import gradient_boosting as original_gb
import random_forest as rf

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/gradient_boosting_random_search'
DRIVERS = rf.TRAIN_DRIVERS
LABELS = rf.CLASSES
SEED = 42
N_CANDIDATES = 30
SEARCH_SPACE = {
    'n_estimators': {'distribution': 'discrete_uniform', 'inclusive': [100, 499]},
    'learning_rate': {'distribution': 'log_uniform', 'bounds': [0.01, 0.2]},
    'max_depth': {'distribution': 'discrete_uniform', 'inclusive': [1, 5]},
    'min_samples_split': {'distribution': 'discrete_uniform', 'inclusive': [2, 9]},
    'min_samples_leaf': {'distribution': 'discrete_uniform', 'inclusive': [1, 4]},
    'max_features': [None, 'sqrt', 'log2', 0.5],
    'subsample': [0.7, 0.85, 1.0],
}


def parameter_distributions():
    return dict(n_estimators=randint(100, 500), learning_rate=loguniform(0.01, 0.2),
                max_depth=randint(1, 6), min_samples_split=randint(2, 10),
                min_samples_leaf=randint(1, 5), max_features=[None, 'sqrt', 'log2', 0.5],
                subsample=[0.7, 0.85, 1.0])


def native(value):
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [native(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def candidates():
    return native(list(ParameterSampler(parameter_distributions(),
                                       n_iter=N_CANDIDATES, random_state=SEED)))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def install_data_guard():
    """Reject any dataset file outside the five exact development CSVs."""
    data_root = (ROOT / 'data').resolve()
    allowed = {(data_root / 'train' / f'{d}traindata50.csv').resolve() for d in DRIVERS}
    accessed = set()

    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, Path)):
            path = Path(args[0]).resolve()
            if path.is_relative_to(data_root):
                if path not in allowed:
                    raise PermissionError(f'Development-only workflow refused {path}')
                accessed.add(str(path.relative_to(ROOT)).replace('\\', '/'))
    sys.addaudithook(audit)
    return accessed


def load_development():
    """Retain GB feature order; verify RF equivalence to floating-point tolerance."""
    parts, labels, groups, paths = [], [], [], []
    for driver in DRIVERS:
        path = rf.find_files(driver)
        windows, y, g = rf.load_driver(path, driver)
        gb_features = np.stack([original_gb.extract_features(w) for w in windows])
        rf_features = rf.extract_features(windows).to_numpy()
        reordered = gb_features.reshape(-1, 9, 5).transpose(0, 2, 1).reshape(-1, 45)
        # Vectorized RF reductions and per-channel GB reductions sum in different
        # orders. Allow only numerical roundoff, not a different feature definition.
        np.testing.assert_allclose(reordered, rf_features, rtol=1e-12, atol=1e-12)
        parts.append(gb_features)
        labels.append(y)
        groups.append(g)
        paths.append(path)
    return (pd.DataFrame(np.concatenate(parts), columns=original_gb.feature_names()),
            np.concatenate(labels), np.concatenate(groups), paths)


def make_search(jobs, verbose=0):
    return RandomizedSearchCV(
        GradientBoostingClassifier(random_state=SEED),
        parameter_distributions(), n_iter=N_CANDIDATES, random_state=SEED,
        cv=LeaveOneGroupOut(),
        scoring=make_scorer(f1_score, average='macro', labels=LABELS, pos_label=None,
                           zero_division=0),
        n_jobs=jobs, pre_dispatch=jobs, refit=True, error_score='raise', verbose=verbose,
    )


def evaluate(X, y, groups, jobs=1, verbose=0, checkpoint=None):
    if set(groups) != set(DRIVERS):
        raise ValueError('Exactly D1-D5 are required')
    folds, selection, inner, predictions = [], [], [], []
    for driver in DRIVERS:
        started = time.perf_counter()
        train, test = groups != driver, groups == driver
        training_drivers = sorted(set(groups[train]))
        print(f'Outer {driver}: {N_CANDIDATES} candidates; training {training_drivers}', flush=True)
        search = make_search(jobs, verbose)
        with parallel_backend('loky', inner_max_num_threads=1):
            search.fit(X.loc[train], y[train], groups=groups[train])
        if native(search.cv_results_['params']) != candidates():
            raise AssertionError('Sampled configurations changed')
        predicted = search.predict(X.loc[test])
        scores = rf.classification_scores(y[test], predicted)
        folds.append(dict(driver=driver, n_train=int(train.sum()), n_test=int(test.sum()),
                          selected_candidate=int(search.best_index_), **native(search.best_params_),
                          inner_macro_f1=float(search.best_score_), **scores,
                          runtime_seconds=time.perf_counter() - started))
        for number, params in enumerate(search.cv_results_['params']):
            selection.append(dict(held_out_driver=driver, candidate=number, **native(params),
                                  mean_inner_macro_f1=float(search.cv_results_['mean_test_score'][number]),
                                  mean_fit_seconds=float(search.cv_results_['mean_fit_time'][number]),
                                  selected=number == search.best_index_))
            for split, validation in enumerate(training_drivers):
                inner.append(dict(held_out_driver=driver, inner_val_driver=validation,
                                  candidate=number, **native(params),
                                  macro_f1=float(search.cv_results_[f'split{split}_test_score'][number])))
        predictions.extend(dict(driver=driver, row=i, y_true=truth, y_pred=pred)
                           for i, (truth, pred) in enumerate(zip(y[test], predicted)))
        print(f'Completed {driver}: macro-F1={scores["macro_f1"]:.6f}; '
              f'accuracy={scores["accuracy"]:.6f}; {time.perf_counter()-started:.1f}s', flush=True)
        if checkpoint is not None:
            write_frames(checkpoint, folds, selection, inner, predictions)
    return folds, selection, inner, predictions


def write_frames(output, folds, selection, inner, predictions):
    for name, rows in [('lodo_folds', folds), ('hyperparameter_selection', selection),
                       ('hyperparameter_inner_scores', inner), ('predictions', predictions)]:
        pd.DataFrame(rows).to_csv(output / f'{name}.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=6, choices=range(1, 7))
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    # Reproduction must use an empty results directory, never frozen artifacts.
    if not output.is_relative_to((ROOT / 'results').resolve()):
        parser.error('Output must be under results/')
    if output.exists() and any(output.iterdir()):
        parser.error('Output directory is not empty; choose a new results directory')
    output.mkdir(parents=True, exist_ok=True)
    accessed = install_data_guard()
    started = time.perf_counter()
    source_paths = [Path(__file__), ROOT / 'src/gradient_boosting.py', ROOT / 'src/random_forest.py']
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), model='GradientBoostingClassifier',
                    n_candidates=N_CANDIDATES, random_state=SEED, search_space=SEARCH_SPACE,
                    candidates=candidates(), drivers=DRIVERS, d6_used=False,
                    selection_rule='Maximum mean inner macro-F1; ties use first sampled candidate.',
                    outer_folds=5, inner_folds=4, expected_inner_fits=600, expected_refits=5,
                    python_version=platform.python_version(), numpy_version=np.__version__,
                    pandas_version=pd.__version__, scipy_version=scipy.__version__,
                    sklearn_version=sklearn.__version__, jobs=args.jobs,
                    source_sha256_lf={str(p.relative_to(ROOT)).replace('\\', '/'): source_digest(p)
                                      for p in source_paths})
    # Persist the complete plan before reading inputs or fitting any model.
    (output / 'search_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    X, y, groups, paths = load_development()
    rf_summary = json.loads((ROOT / 'results/random_forest/summary.json').read_text())
    inputs = {str(p.relative_to(ROOT)).replace('\\', '/'): digest(p) for p in paths}
    if inputs != rf_summary['input_sha256'] or rf_summary['n_iter'] != N_CANDIDATES:
        raise AssertionError('RF reference has different inputs or candidate count')
    if rf_summary['source_sha256_lf'] != source_digest(ROOT / 'src/random_forest.py'):
        raise AssertionError('RF reference source differs')
    if rf_summary['sklearn_version'] != sklearn.__version__:
        raise AssertionError('RF reference sklearn version differs')
    outputs = evaluate(X, y, groups, args.jobs, verbose=2, checkpoint=output)
    folds, selection, inner, predictions = outputs
    write_frames(output, *outputs)
    pred = pd.DataFrame(predictions)
    cm = confusion_matrix(pred.y_true, pred.y_pred, labels=LABELS)
    pd.DataFrame(cm, index=['Actual '+c for c in LABELS],
                 columns=['Predicted '+c for c in LABELS]).to_csv(output / 'confusion_matrix.csv')
    summary = dict(**manifest, input_sha256=inputs, data_files_opened=sorted(accessed),
                   feature_names=original_gb.feature_names(), n_features=X.shape[1], n_windows=len(y),
                   rf_features_equivalent=True, feature_comparison_rtol=1e-12,
                   feature_comparison_atol=1e-12, class_order=LABELS,
                   runtime_seconds=time.perf_counter()-started, folds=folds,
                   manifest_sha256=digest(output / 'search_manifest.json'))
    frame = pd.DataFrame(folds)
    for metric in ['accuracy', 'precision', 'recall', 'macro_f1']:
        summary[metric+'_mean'] = float(frame[metric].mean())
        summary[metric+'_std'] = float(frame[metric].std(ddof=1))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(frame[['driver', 'accuracy', 'macro_f1']].to_string(index=False), flush=True)
    print(f'Mean macro-F1: {summary["macro_f1_mean"]:.6f} +/- {summary["macro_f1_std"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
