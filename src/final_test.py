"""Freeze RF/GB on D1-D5, then evaluate the frozen models once on D6.

Run `train` before `evaluate`. Selection scores are development scores, not
the independent D6 results. Serialized models stay in ignored data/.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import platform
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import confusion_matrix

import gradient_boosting as gb
import random_forest as rf

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/final_test'
MODEL_DIR = ROOT / 'data/final_models'
TEST_PATH = ROOT / 'data/validation/D6validationdata50.csv'
LABELS = ['NORMAL', 'DROWSY', 'AGGRESSIVE']


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path, source=False):
    content = Path(path).read_bytes()
    if source:
        content = content.replace(b'\r\n', b'\n')
    return hashlib.sha256(content).hexdigest()


def source_hashes():
    return {name: digest(ROOT / 'src' / name, True)
            for name in ('random_forest.py', 'gradient_boosting.py', 'final_test.py')}


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__,
                pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def features(windows):
    x_rf = rf.extract_features(windows)
    x_gb = pd.DataFrame(np.vstack([gb.extract_features(w) for w in windows]), columns=gb.feature_names())
    # Same statistics, different retained column orders in the two models.
    reordered = x_rf.to_numpy().reshape(len(windows), 5, 9).transpose(0, 2, 1).reshape(len(windows), 45)
    if not np.allclose(reordered, x_gb.to_numpy(), rtol=1e-12, atol=1e-12):
        raise ValueError('Feature representations disagree after aligning column order.')
    return x_rf, x_gb


def load_development():
    paths = [rf.find_files(d) for d in rf.TRAIN_DRIVERS]
    loaded = [rf.load_driver(path, driver) for path, driver in zip(paths, rf.TRAIN_DRIVERS)]
    windows = np.concatenate([part[0] for part in loaded])
    y = np.concatenate([part[1] for part in loaded])
    groups = np.concatenate([part[2] for part in loaded])
    if len(y) != 5316 or set(groups) != set(rf.TRAIN_DRIVERS):
        raise ValueError('Unexpected development data: expected 5,316 windows from D1-D5.')
    x_rf, frame_gb = features(windows)
    frame_gb['driver'] = np.array([int(d[1:]) for d in groups])
    frame_gb['label'] = y
    return x_rf, frame_gb, y, groups, paths


def load_test():
    windows, y, _ = rf.load_driver(TEST_PATH, 'D6')
    if len(y) != 895 or set(y) != set(LABELS):
        raise ValueError('Unexpected D6 data: expected 895 windows and all three classes.')
    x_rf, x_gb = features(windows)
    return x_rf, x_gb, y


def train(output=OUTPUT, model_dir=MODEL_DIR, jobs=6):
    output, model_dir = Path(output), Path(model_dir)
    if (output / 'frozen_protocol.json').exists() or (output / 'evaluation_started.json').exists():
        raise FileExistsError('A frozen experiment already exists; existing results will not be overwritten.')
    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    x_rf, frame_gb, y, groups, paths = load_development()
    print(f'Development data: {len(y)} windows, D1-D5 only. D6 is not loaded.', flush=True)
    print('RF: 30 candidates x five development-driver folds, then refit on all five.', flush=True)
    search = rf.hyperparameter_tuning(x_rf, y, groups, jobs=jobs)
    candidates, scores = [], []
    for candidate, params in enumerate(search.cv_results_['params']):
        candidates.append(dict(candidate=candidate, **params,
                               mean_macro_f1=float(search.cv_results_['mean_test_score'][candidate]),
                               selected=candidate == search.best_index_))
        for split, driver in enumerate(sorted(set(groups))):
            scores.append(dict(candidate=candidate, validation_driver=str(driver),
                               macro_f1=float(search.cv_results_[f'split{split}_test_score'][candidate])))
    pd.DataFrame(candidates).to_csv(output / 'rf_selection.csv', index=False)
    pd.DataFrame(scores).to_csv(output / 'rf_validation_scores.csv', index=False)
    print(f'RF selected: {search.best_params_}', flush=True)

    print('GB: six configurations across five development-driver folds.', flush=True)
    best, ranked, inner = gb.select_hyperparameters(frame_gb, gb.feature_names())
    params_gb = dict(n_estimators=best['n_estimators'], learning_rate=best['learning_rate'])
    model_gb = gb.make_model(**params_gb)
    model_gb.fit(frame_gb[gb.feature_names()].to_numpy(dtype=np.float64), y)
    for row in ranked:
        row['selected'] = row['n_estimators'] == best['n_estimators'] and row['learning_rate'] == best['learning_rate']
    pd.DataFrame(ranked).to_csv(output / 'gb_selection.csv', index=False)
    pd.DataFrame(inner).to_csv(output / 'gb_validation_scores.csv', index=False)
    print(f'GB selected: {params_gb}', flush=True)

    models = {'random_forest': search.best_estimator_, 'gradient_boosting': model_gb}
    model_hashes = {}
    for name, model in models.items():
        path = model_dir / f'{name}.pkl'
        with path.open('wb') as stream:
            pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
        model_hashes[name] = digest(path)
    protocol = dict(
        frozen_at_utc=now(), train_drivers=rf.TRAIN_DRIVERS, test_driver='D6',
        d6_loaded_during_training=False, n_train=len(y), window_samples=50, channels=9,
        class_order=LABELS, random_state=42, versions=versions(),
        rf_candidates=rf.N_ITER, rf_parameter_ranges_inclusive=rf.PARAMETER_RANGES,
        gb_grid=dict(n_estimators=list(gb.N_ESTIMATORS_GRID), learning_rate=list(gb.LEARNING_RATES)),
        selected_parameters={'random_forest': search.best_params_, 'gradient_boosting': params_gb},
        fixed_parameters={'random_forest': dict(random_state=42, n_jobs=1),
                          'gradient_boosting': dict(max_depth=gb.MAX_DEPTH, random_state=gb.RANDOM_STATE)},
        selection_scores={'random_forest': float(search.best_score_), 'gradient_boosting': float(best['inner_macro_f1'])},
        selection_rule='Mean LODO macro-F1 on D1-D5. RF ties: first sampled candidate. GB ties: fewer trees, then lower learning rate.',
        feature_orders={'random_forest': rf.FEATURE_NAMES, 'gradient_boosting': gb.feature_names()},
        input_sha256={str(p.relative_to(ROOT)).replace('\\', '/'): digest(p) for p in paths},
        source_sha256_lf=source_hashes(), model_sha256=model_hashes,
        training_runtime_seconds=time.perf_counter()-started, rf_search_workers=jobs,
        actual_fits={'random_forest': rf.N_ITER * 5 + 1, 'gradient_boosting': 5 * len(gb.LEARNING_RATES) + 1},
    )
    write_json(output / 'frozen_protocol.json', protocol)
    print('Both models frozen and saved. D6 has not been loaded.', flush=True)
    return protocol


def evaluate(output=OUTPUT, model_dir=MODEL_DIR):
    output, model_dir = Path(output), Path(model_dir)
    if (output / 'evaluation_started.json').exists() or (output / 'summary.json').exists():
        raise FileExistsError('D6 evaluation already started; use the read-only verification script.')
    protocol_path = output / 'frozen_protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    if protocol['source_sha256_lf'] != source_hashes() or protocol['versions'] != versions():
        raise ValueError('Source or environment changed after freezing the models.')
    if protocol['train_drivers'] != rf.TRAIN_DRIVERS or protocol['d6_loaded_during_training']:
        raise ValueError('Invalid training provenance.')
    models = {}
    for name, expected_hash in protocol['model_sha256'].items():
        path = model_dir / f'{name}.pkl'
        if digest(path) != expected_hash:
            raise ValueError(f'Model changed after freezing: {name}')
        # Only our locally generated, hash-verified model files are loaded.
        with path.open('rb') as stream:
            models[name] = pickle.load(stream)
        expected = {**protocol['selected_parameters'][name], **protocol['fixed_parameters'][name]}
        if any(models[name].get_params()[k] != v for k, v in expected.items()):
            raise ValueError(f'Model parameters differ from the frozen protocol: {name}')
    write_json(output / 'evaluation_started.json', dict(started_at_utc=now(), frozen_protocol_sha256=digest(protocol_path)))
    started = time.perf_counter()
    x_rf, x_gb, y = load_test()
    inputs = {'random_forest': x_rf, 'gradient_boosting': x_gb.to_numpy(dtype=np.float64)}
    predictions = pd.DataFrame(dict(driver='D6', row=np.arange(len(y)), y_true=y))
    metrics = {}
    per_class = []
    for name, model in models.items():
        pred = model.predict(inputs[name])
        predictions[name] = pred
        metrics[name] = rf.classification_scores(y, pred)
        cm = confusion_matrix(y, pred, labels=LABELS)
        pd.DataFrame(cm, index=[f'Actual {x}' for x in LABELS], columns=[f'Predicted {x}' for x in LABELS]).to_csv(output / f'{name}_confusion_matrix.csv')
        for i, label in enumerate(LABELS):
            tp, support, predicted = int(cm[i,i]), int(cm[i,:].sum()), int(cm[:,i].sum())
            per_class.append(dict(model=name, label=label, support=support,
                                  precision=tp/predicted if predicted else 0.0,
                                  recall=tp/support if support else 0.0,
                                  f1=2*tp/(support+predicted) if support+predicted else 0.0))
    predictions.to_csv(output / 'predictions.csv', index=False)
    pd.DataFrame(per_class).to_csv(output / 'per_class.csv', index=False)
    summary = dict(evaluated_at_utc=now(), test_driver='D6', n_test=len(y), n_train=protocol['n_train'],
                   class_order=LABELS, class_counts={label: int(np.sum(y == label)) for label in LABELS},
                   metrics=metrics, selected_parameters=protocol['selected_parameters'],
                   frozen_protocol_sha256=digest(protocol_path), test_input_sha256=digest(TEST_PATH),
                   evaluation_runtime_seconds=time.perf_counter()-started,
                   interpretation='Single held-out driver. No across-driver SD is available for D6. No tuning on D6.')
    write_json(output / 'summary.json', summary)
    lines = ['Final held-out evaluation: D6', f'Train: {protocol["n_train"]} windows from D1-D5; test: {len(y)} windows.',
             'Parameters selected and models frozen before loading D6.', '']
    for name, values in metrics.items():
        lines.append(f'{name}: accuracy={values["accuracy"]:.6f}, macro-F1={values["macro_f1"]:.6f}, precision={values["precision"]:.6f}, recall={values["recall"]:.6f}')
    lines.extend(['', summary['interpretation']])
    (output / 'report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['train', 'evaluate'])
    parser.add_argument('--jobs', type=int, choices=range(1, 7), default=6)
    args = parser.parse_args()
    if args.phase == 'train':
        train(jobs=args.jobs)
    else:
        evaluate()


if __name__ == '__main__':
    main()
