"""Supplementary Logistic Regression evaluation on the already-inspected D6.

Select the existing six configurations using D1-D5 driver validation, freeze
the fitted pipeline, then evaluate D6 in a separate process. Existing model
results are never overwritten. This is not a new first-use holdout experiment.
"""
import argparse
import hashlib
import json
import pickle
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import gradient_boosting as features
import logistic_regression as lr

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/logistic_regression_final_test'
MODELS = ROOT / 'data/logistic_regression_final_test'
TEST_PATH = ROOT / 'data/validation/D6validationdata50.csv'
SOURCES = ('src/logistic_regression_final_test.py', 'src/logistic_regression.py',
           'src/gradient_boosting.py')


def digest(path, source=False):
    content = Path(path).read_bytes()
    return hashlib.sha256(content.replace(b'\r\n', b'\n') if source else content).hexdigest()


def sources():
    return {p: digest(ROOT / p, True) for p in SOURCES}


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__,
                pandas=pd.__version__, sklearn=sklearn.__version__)


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, content):
    Path(path).write_text(json.dumps(content, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def install_training_guard(model_dir):
    """Block all project data except the five exact development inputs."""
    data_root = (ROOT / 'data').resolve()
    allowed = {(data_root / 'train' / f'D{d}traindata50.csv').resolve() for d in lr.DRIVERS}
    opened = set()

    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, Path)):
            path = Path(args[0]).resolve()
            if path.is_relative_to(data_root) and not path.is_relative_to(model_dir.resolve()):
                if path not in allowed:
                    raise PermissionError(f'Logistic Regression training cannot access {path}')
                opened.add(path.relative_to(ROOT).as_posix())
    sys.addaudithook(audit)
    return opened


def select_final_settings(frame):
    lr.validate_frame(frame, lr.DRIVERS)
    scores = {(c, weight): [] for c in lr.C_GRID for weight in lr.CLASS_WEIGHTS}
    validations = []
    for driver in lr.DRIVERS:
        train = frame[frame.driver != driver]
        validation = frame[frame.driver == driver]
        for c in lr.C_GRID:
            for weight in lr.CLASS_WEIGHTS:
                predicted, audit = lr.fit_predict(train, validation, c, weight)
                score = float(lr.classification_scores(validation.label, predicted)['macro_f1'])
                scores[c, weight].append(score)
                validations.append(dict(validation_driver=f'D{driver}', C=c,
                                        class_weight=lr.weight_name(weight), macro_f1=score,
                                        train_drivers='|'.join(f'D{d}' for d in sorted(set(train.driver))),
                                        n_validation=len(validation), **audit))
        print(f'D{driver} validation: six configurations complete', flush=True)
    ranked = [dict(C=c, class_weight=lr.weight_name(w),
                   mean_inner_macro_f1=float(np.mean(values)))
              for (c, w), values in scores.items()]
    best = lr.choose_best(ranked)
    return best, [{**r, 'selected': r == best} for r in ranked], validations


def fit_final_pipeline(frame, best):
    lr.validate_frame(frame, lr.DRIVERS)
    X = frame[lr.feature_names()].to_numpy(dtype=np.float64)
    weight = None if best['class_weight'] == 'none' else best['class_weight']
    pipeline = lr.make_model(best['C'], weight)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        pipeline.fit(X, frame.label.to_numpy())
    scaler = pipeline.named_steps['scaler']
    np.testing.assert_allclose(scaler.mean_, X.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaler.var_, X.var(axis=0), rtol=1e-12, atol=1e-12)
    if int(scaler.n_samples_seen_) != len(frame):
        raise ValueError('Final scaler training size differs')
    return pipeline


def train(output=OUTPUT, model_dir=MODELS):
    if any(p.exists() and any(p.iterdir()) for p in (output, model_dir)):
        raise FileExistsError('Choose new empty result and model directories; saved runs are preserved.')
    if sklearn.__version__ != '1.8.0':
        raise RuntimeError('Use the pinned scikit-learn 1.8.0 environment.')
    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    accessed = install_training_guard(model_dir)
    started = time.perf_counter()
    historical = json.loads((ROOT / 'results/logistic_regression/summary.json').read_text())
    input_hashes = {p: digest(ROOT / p) for p in historical['input_sha256']}
    if input_hashes != historical['input_sha256']:
        raise ValueError('Development inputs differ from the existing Logistic Regression experiment.')
    manifest = dict(created_at_utc=now(), train_drivers=[f'D{d}' for d in lr.DRIVERS],
                    configurations=[dict(C=c, class_weight=w) for c in lr.C_GRID for w in lr.CLASS_WEIGHTS],
                    validation_folds=5, n_validation_fits=30, n_final_refits=1,
                    selection_rule='Maximum unweighted mean driver-validation macro-F1; stop on an exact tie.',
                    prior_d6_evaluation=True, d6_used_for_selection=False,
                    source_sha256_lf=sources(), input_sha256=input_hashes, versions=versions())
    write_json(output / 'selection_manifest.json', manifest)
    frame = lr.load_drivers(lr.DRIVERS)
    if len(frame) != 5316:
        raise ValueError('Expected 5,316 development windows')
    best, selection, validation = select_final_settings(frame)
    model = fit_final_pipeline(frame, best)
    model_path = model_dir / 'logistic_regression.pkl'
    with model_path.open('wb') as stream:
        pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    predictions = model.predict(frame[lr.feature_names()].to_numpy(dtype=np.float64))
    training_metrics = lr.classification_scores(frame.label, predictions)
    per_driver = []
    for driver in lr.DRIVERS:
        mask = frame.driver.to_numpy() == driver
        per_driver.append(dict(driver=f'D{driver}', n_windows=int(mask.sum()),
                               **lr.classification_scores(frame.label.to_numpy()[mask], predictions[mask])))
    pd.DataFrame(selection).to_csv(output / 'selection.csv', index=False)
    pd.DataFrame(validation).to_csv(output / 'validation_scores.csv', index=False)
    pd.DataFrame(per_driver).to_csv(output / 'training_by_driver.csv', index=False)
    protocol = dict(**manifest, frozen_at_utc=now(), n_train=len(frame),
                    selected_parameters=dict(C=best['C'], class_weight=None if best['class_weight']=='none' else best['class_weight']),
                    selection_macro_f1=best['mean_inner_macro_f1'],
                    model_sha256=digest(model_path), feature_names=lr.feature_names(),
                    n_features=45, window_samples=50, random_state=lr.RANDOM_STATE,
                    solver='lbfgs', regularization='L2', max_iter=lr.MAX_ITER, tol=lr.TOL,
                    class_order=lr.LABELS, all_fits_converged=True,
                    final_fit_iterations=int(model.named_steps['classifier'].n_iter_.max()),
                    scaler_n_samples=int(model.named_steps['scaler'].n_samples_seen_),
                    training_metrics=training_metrics,
                    training_driver_mean_macro_f1=float(np.mean([r['macro_f1'] for r in per_driver])),
                    data_files_opened=sorted(accessed), d6_loaded_during_training=False,
                    training_wall_seconds=time.perf_counter()-started)
    write_json(output / 'frozen_protocol.json', protocol)
    print(json.dumps({k: protocol[k] for k in ('selected_parameters','selection_macro_f1','training_metrics','training_wall_seconds')}, indent=2))


def frozen_model(output, model_dir):
    protocol = json.loads((output / 'frozen_protocol.json').read_text())
    if protocol['source_sha256_lf'] != sources() or protocol['versions'] != versions():
        raise ValueError('Frozen source or environment changed.')
    for p, expected in protocol['input_sha256'].items():
        if digest(ROOT / p) != expected:
            raise ValueError(f'Development input changed: {p}')
    model_path = model_dir / 'logistic_regression.pkl'
    if digest(model_path) != protocol['model_sha256']:
        raise ValueError('Frozen pipeline hash changed.')
    with model_path.open('rb') as stream:
        model = pickle.load(stream)
    for key, value in protocol['selected_parameters'].items():
        if model.named_steps['classifier'].get_params()[key] != value:
            raise ValueError('Pipeline parameters disagree with frozen protocol.')
    return model, protocol


def load_final_input():
    frame = pd.read_csv(TEST_PATH)
    y = frame.label.str.strip().str.upper().to_numpy()
    X = np.stack([features.extract_features(features.parse_window(row)) for row in frame.data])
    if X.shape != (895, 45) or set(y) != set(lr.LABELS) or not np.isfinite(X).all():
        raise ValueError('Unexpected final-test data.')
    return X, y


def evaluate(output=OUTPUT, model_dir=MODELS):
    if (output / 'evaluation_started.json').exists():
        raise FileExistsError('Evaluation already started; use verify instead.')
    model, protocol = frozen_model(output, model_dir)
    write_json(output / 'evaluation_started.json', dict(started_at_utc=now(), frozen_protocol_sha256=digest(output / 'frozen_protocol.json')))
    started = time.perf_counter()
    X, y = load_final_input()
    pred, proba = model.predict(X), model.predict_proba(X)
    classes = model.named_steps['classifier'].classes_.tolist()
    results = pd.DataFrame(dict(driver='D6', row=np.arange(len(y)), y_true=y, y_pred=pred))
    for label in lr.LABELS:
        results['probability_'+label] = proba[:, classes.index(label)]
    results.to_csv(output / 'predictions.csv', index=False)
    matrix = confusion_matrix(y, pred, labels=lr.LABELS)
    pd.DataFrame(matrix, index=['Actual '+c for c in lr.LABELS], columns=['Predicted '+c for c in lr.LABELS]).to_csv(output / 'confusion_matrix.csv')
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=lr.LABELS, zero_division=0)
    pd.DataFrame(dict(label=lr.LABELS, precision=precision, recall=recall, f1=f1, support=support)).to_csv(output / 'per_class.csv', index=False)
    summary = dict(model='Logistic Regression', test_driver='D6', evaluated_at_utc=now(),
                   n_test=len(y), n_train=protocol['n_train'], metrics=lr.classification_scores(y, pred),
                   class_order=lr.LABELS, class_counts={c:int(np.sum(y==c)) for c in lr.LABELS},
                   selected_parameters=protocol['selected_parameters'], selection_macro_f1=protocol['selection_macro_f1'],
                   training_metrics=protocol['training_metrics'],
                   training_driver_mean_macro_f1=protocol['training_driver_mean_macro_f1'],
                   training_wall_seconds=protocol['training_wall_seconds'], evaluation_wall_seconds=time.perf_counter()-started,
                   frozen_protocol_sha256=digest(output / 'frozen_protocol.json'), model_sha256=protocol['model_sha256'],
                   test_input_sha256=digest(TEST_PATH), source_sha256_lf=sources(),
                   prior_d6_evaluation=True, d6_used_for_selection=False, all_fits_converged=True,
                   interpretation='Supplementary baseline evaluation after the presentation. D6 had already been inspected for the ensemble comparison. '
                   'The existing six Logistic Regression configurations were selected using D1-D5 only, then the pipeline was frozen before D6 prediction. '
                   'No threshold or hyperparameter was adjusted using D6. One test driver does not establish performance across new drivers.')
    write_json(output / 'summary.json', summary)
    (output / 'report.txt').write_text('Supplementary Logistic Regression evaluation on D6\n\n'+summary['interpretation']+'\n\n'+
        f"Selected C={summary['selected_parameters']['C']}, class_weight={summary['selected_parameters']['class_weight']}.\n"+
        f"D1-D5 selection macro-F1: {summary['selection_macro_f1']:.6f}\n"+
        f"D6 accuracy: {summary['metrics']['accuracy']:.6f}; macro-F1: {summary['metrics']['macro_f1']:.6f}\n"+
        'Training scores are in-sample diagnostics, not independent validation scores.\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


def verify(output=OUTPUT, model_dir=MODELS):
    model, protocol = frozen_model(output, model_dir)
    saved = json.loads((output / 'summary.json').read_text())
    if digest(TEST_PATH) != saved['test_input_sha256']:
        raise ValueError('D6 input changed')
    X, y = load_final_input()
    frame = pd.read_csv(output / 'predictions.csv')
    assert frame.driver.eq('D6').all()
    np.testing.assert_array_equal(frame.row, np.arange(len(y)))
    np.testing.assert_array_equal(frame.y_true, y)
    np.testing.assert_array_equal(frame.y_pred, model.predict(X))
    p = model.predict_proba(X)
    classes = model.named_steps['classifier'].classes_.tolist()
    np.testing.assert_allclose(frame[['probability_'+c for c in lr.LABELS]], p[:, [classes.index(c) for c in lr.LABELS]], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(frame[['probability_'+c for c in lr.LABELS]].sum(axis=1), 1.)
    for key, value in lr.classification_scores(y, frame.y_pred).items():
        np.testing.assert_allclose(value, saved['metrics'][key], rtol=1e-12)
    np.testing.assert_array_equal(confusion_matrix(y, frame.y_pred, labels=lr.LABELS), pd.read_csv(output / 'confusion_matrix.csv', index_col=0))
    selection = pd.read_csv(output / 'selection.csv')
    validation = pd.read_csv(output / 'validation_scores.csv')
    assert len(selection) == 6 and len(validation) == 30 and selection.selected.sum() == 1
    for row in selection.itertuples(index=False):
        part = validation[(validation.C==row.C) & (validation.class_weight==row.class_weight)]
        assert set(part.validation_driver)=={f'D{d}' for d in lr.DRIVERS}
        np.testing.assert_allclose(row.mean_inner_macro_f1, part.macro_f1.mean(), rtol=1e-12)
    for row in validation.itertuples(index=False):
        assert set(row.train_drivers.split('|'))=={f'D{d}' for d in lr.DRIVERS}-{row.validation_driver}
        assert row.n_train == row.scaler_n_samples and row.n_train+row.n_validation == 5316
        assert row.scaler_mean_max_abs_error < 1e-12 and row.scaler_variance_max_abs_error < 1e-12
    selected = selection.loc[selection.selected].iloc[0]
    assert selected.mean_inner_macro_f1 == selection.mean_inner_macro_f1.max()
    np.testing.assert_allclose(selected.mean_inner_macro_f1, protocol['selection_macro_f1'])
    assert protocol['d6_loaded_during_training'] is False
    assert protocol['frozen_at_utc'] < saved['evaluated_at_utc']
    result = dict(verified=True, windows=len(y), fits=31, probabilities_reproduced=True,
                  metrics_reconstructed=True, train_validation_driver_isolation=True, training_scaler_audits_passed=True,
                  frozen_model_unchanged=True, source_and_input_hashes_unchanged=True)
    write_json(output / 'verification.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['train', 'evaluate', 'verify'])
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--model-dir', type=Path, default=MODELS)
    args = parser.parse_args()
    out, models = args.output_dir.resolve(), args.model_dir.resolve()
    if not out.is_relative_to(ROOT/'results') or not models.is_relative_to(ROOT/'data'):
        parser.error('Output must be inside results/ and models inside data/.')
    globals()[args.phase](out, models)


if __name__ == '__main__':
    main()
