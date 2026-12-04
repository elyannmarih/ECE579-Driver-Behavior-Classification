"""Supplementary resubstitution-versus-held-out diagnostics for fixed models.

Reuses selected configurations, never retunes, and preserves the original runs.
A train/test gap combines possible overfitting and cross-driver distribution
shift; this descriptive analysis cannot separate their contributions.
"""
import argparse
import json
import pickle
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import ParameterSampler

import final_test as final
import gradient_boosting as original_gb
import gradient_boosting_random_search as gb
import logistic_regression as lr
import random_forest as rf

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/train_test_diagnostics'
MODEL_NAMES = {'random_forest': 'Random Forest', 'gradient_boosting': 'Gradient Boosting',
               'logistic_regression': 'Logistic Regression'}
RESULTS = {'random_forest': ROOT / 'results/random_forest',
           'gradient_boosting': ROOT / 'results/gradient_boosting_random_search',
           'logistic_regression': ROOT / 'results/logistic_regression'}


def scores(y, prediction):
    return {'accuracy': float(accuracy_score(y, prediction)),
            'macro_f1': float(f1_score(y, prediction, labels=rf.CLASSES,
                                      average='macro', zero_division=0))}


def selected_settings(model_name, driver):
    """Recover exact sampled parameters, not rounded presentation values."""
    selected = pd.read_csv(RESULTS[model_name] / 'hyperparameter_selection.csv')
    key = int(driver[1:]) if model_name == 'logistic_regression' else driver
    selected = selected[(selected.held_out_driver == key) & selected.selected]
    if len(selected) != 1:
        raise ValueError('Expected exactly one archived selection for this fold')
    row = selected.iloc[0]
    if model_name == 'logistic_regression':
        return {'C': float(row.C), 'class_weight': None if row.class_weight == 'none' else row.class_weight}
    candidate = int(row.candidate)
    if model_name == 'random_forest':
        candidates = list(ParameterSampler(rf.parameter_distributions(), n_iter=rf.N_ITER,
                                          random_state=rf.RANDOM_STATE))
        params = gb.native(candidates[candidate])
    else:
        manifest = json.loads((RESULTS[model_name] / 'search_manifest.json').read_text())
        candidates = manifest['candidates']
        if candidates != gb.candidates():
            raise ValueError('Current candidate generator differs from archived manifest')
        params = candidates[candidate]
    for name, value in params.items():
        archived = row[name]
        if value is None:
            if not pd.isna(archived):
                raise ValueError('Archived candidate differs')
        elif isinstance(value, (int, float)):
            np.testing.assert_allclose(float(archived), value, rtol=1e-14, atol=1e-14)
        elif str(archived) != value:
            raise ValueError('Archived candidate differs')
    return params


def make_model(name, params):
    if name == 'random_forest':
        return RandomForestClassifier(**params, random_state=42, n_jobs=1)
    if name == 'gradient_boosting':
        return GradientBoostingClassifier(**params, random_state=42)
    return lr.make_model(params['C'], params['class_weight'])


def fit_fixed(model, X, y, groups, driver, scaler=False):
    if driver not in rf.TRAIN_DRIVERS or set(groups) != set(rf.TRAIN_DRIVERS):
        raise ValueError('Exactly D1-D5 required for the development diagnostics')
    train = groups != driver
    test = groups == driver
    if set(groups[train]) & set(groups[test]):
        raise ValueError('Training and evaluation drivers overlap')
    # Original Logistic Regression fits NumPy arrays, not feature-name frames.
    x_train = X.loc[train].to_numpy() if scaler else X.loc[train]
    x_test = X.loc[test].to_numpy() if scaler else X.loc[test]
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(x_train, y[train])
    if scaler:
        fitted = model.named_steps['scaler']
        np.testing.assert_allclose(fitted.mean_, x_train.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(fitted.var_, x_train.var(axis=0), rtol=1e-12, atol=1e-12)
        if int(fitted.n_samples_seen_) != len(x_train):
            raise ValueError('Scaler sample count differs from training split')
    return model, train, test, model.predict(x_train), model.predict(x_test)


def diagnostics_row(name, driver, y_train, pred_train, y_test, pred_test, params, scope):
    training, heldout = scores(y_train, pred_train), scores(y_test, pred_test)
    return dict(model=MODEL_NAMES[name], model_key=name, driver=driver, scope=scope,
                n_train=len(y_train), n_test=len(y_test),
                **{'train_' + k: v for k, v in training.items()},
                **{'test_' + k: v for k, v in heldout.items()},
                **{k + '_gap': training[k] - heldout[k] for k in training},
                parameters=json.dumps(params, sort_keys=True))


def verify_original(name, driver, y, prediction):
    folds = pd.read_csv(RESULTS[name] / 'lodo_folds.csv')
    key = int(driver[1:]) if name == 'logistic_regression' else driver
    fold = folds.loc[folds.driver == key].iloc[0]
    for metric, value in scores(y, prediction).items():
        np.testing.assert_allclose(value, fold[metric], rtol=0, atol=1e-14)
    if name == 'logistic_regression':
        saved = pd.read_csv(RESULTS[name] / 'driver_confusion.csv')
        saved = saved[saved.driver == key].pivot(index='actual', columns='predicted', values='count')
        np.testing.assert_array_equal(confusion_matrix(y, prediction, labels=rf.CLASSES),
                                      saved.loc[rf.CLASSES, rf.CLASSES].to_numpy())
        return 'exact per-driver confusion matrix and metrics'
    saved = pd.read_csv(RESULTS[name] / 'predictions.csv')
    saved = saved[saved.driver == driver].sort_values('row')
    np.testing.assert_array_equal(saved.row.to_numpy(), np.arange(len(y)))
    np.testing.assert_array_equal(saved.y_true.to_numpy(), y)
    np.testing.assert_array_equal(saved.y_pred.to_numpy(), prediction)
    return 'exact per-window labels and metrics'


def final_models():
    old = json.loads((ROOT / 'results/final_test/frozen_protocol.json').read_text())
    current = json.loads((ROOT / 'results/final_test_random_search/frozen_protocol.json').read_text())
    specs = {
        'random_forest': (ROOT / 'data/final_models/random_forest.pkl',
                          old['model_sha256']['random_forest'], old['selected_parameters']['random_forest']),
        'gradient_boosting': (ROOT / 'data/final_models_random_search/gradient_boosting.pkl',
                             current['model_sha256'], current['selected_parameters']),
    }
    models = {}
    for name, (path, expected_hash, params) in specs.items():
        if final.digest(path) != expected_hash:
            raise ValueError(f'Frozen checkpoint hash mismatch: {name}')
        with path.open('rb') as stream:
            model = pickle.load(stream)
        if any(model.get_params()[k] != v for k, v in params.items()):
            raise ValueError('Checkpoint settings differ from frozen protocol')
        models[name] = (model, params, expected_hash)
    return models


def plot(rows, output):
    development = rows[rows.scope == 'development_outer_fold']
    colors = ['#3B82F6', '#E77B24', '#64748B']
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5), sharey=True, layout='constrained')
    for ax, name, color in zip(axes, MODEL_NAMES.values(), colors):
        data = development[development.model == name].sort_values('driver')
        ax.plot(data.driver, data.train_macro_f1, 'o--', color=color, alpha=.6, label='Training')
        ax.plot(data.driver, data.test_macro_f1, 'o-', color=color, label='Held-out driver')
        ax.set(title=name, xlabel='Held-out driver', ylim=(0, 1.04))
        ax.grid(axis='y', color='#e2e8f0')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='lower left', frameon=False, fontsize=9)
    axes[0].set_ylabel('Macro-F1')
    fig.savefig(output / 'train_test_by_driver.png', dpi=200, facecolor='white')
    plt.close(fig)
    means = development.groupby('model')[['train_macro_f1', 'test_macro_f1']].mean().reindex(MODEL_NAMES.values())
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout='constrained')
    x = np.arange(len(means))
    for offset, column, label, alpha in [(-.18, 'train_macro_f1', 'Training', .35),
                                       (.18, 'test_macro_f1', 'Held-out driver', 1.)]:
        bars = ax.bar(x + offset, means[column], .35, color=colors, alpha=alpha, label=label)
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=10)
    ax.set(xticks=x, xticklabels=['Random Forest', 'Gradient Boosting', 'Logistic Regression'],
           ylim=(0, 1.1), ylabel='Mean macro-F1 across D1-D5', title='Training and held-out-driver performance')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', frameon=False)
    ax.grid(axis='y', color='#e2e8f0'); ax.set_axisbelow(True)
    fig.savefig(output / 'train_test_mean.png', dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose an empty diagnostics output directory')
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if final.versions()['sklearn'] != '1.8.0':
        raise RuntimeError('Use the archived scikit-learn 1.8.0 environment')
    paths = []
    for name, directory in RESULTS.items():
        paths.extend(directory / f for f in ('summary.json', 'hyperparameter_selection.csv', 'lodo_folds.csv'))
        paths.append(directory / ('driver_confusion.csv' if name == 'logistic_regression' else 'predictions.csv'))
    paths.extend([ROOT / 'results/gradient_boosting_random_search/search_manifest.json',
                  ROOT / 'results/final_test/frozen_protocol.json',
                  ROOT / 'results/final_test_random_search/frozen_protocol.json',
                  ROOT / 'results/final_test_random_search/predictions.csv'])
    paths.extend(ROOT / 'src' / n for n in ('random_forest.py', 'gradient_boosting.py',
                                          'gradient_boosting_random_search.py', 'logistic_regression.py', 'final_test.py'))
    paths.extend(rf.find_files(d) for d in rf.TRAIN_DRIVERS)
    paths.append(final.TEST_PATH)
    before = {p.relative_to(ROOT).as_posix(): final.digest(p) for p in paths}
    x_rf, frame_gb, y, groups, _ = final.load_development()
    x_gb = frame_gb[original_gb.feature_names()]
    features = {'random_forest': x_rf, 'gradient_boosting': x_gb, 'logistic_regression': x_gb}
    rows, verification, probabilities = [], [], []
    for name in MODEL_NAMES:
        for driver in rf.TRAIN_DRIVERS:
            params = selected_settings(name, driver)
            model, train, test, pred_train, pred_test = fit_fixed(
                make_model(name, params), features[name], y, groups, driver,
                scaler=name == 'logistic_regression')
            result = verify_original(name, driver, y[test], pred_test)
            verification.append(dict(model=MODEL_NAMES[name], driver=driver, match=result))
            row = diagnostics_row(name, driver, y[train], pred_train, y[test], pred_test,
                                  params, 'development_outer_fold')
            rows.append(row)
            Xtest = features[name].loc[test]
            if name == 'logistic_regression':
                Xtest = Xtest.to_numpy()
            proba = model.predict_proba(Xtest)
            for i, (truth, prediction) in enumerate(zip(y[test], pred_test)):
                probabilities.append(dict(model=name, driver=driver, row=i, y_true=truth, y_pred=prediction,
                    **{f'probability_{c}': float(proba[i, list(model.classes_).index(c)]) for c in rf.CLASSES}))
            print(f'{MODEL_NAMES[name]} {driver}: train={row["train_macro_f1"]:.4f}, test={row["test_macro_f1"]:.4f}', flush=True)
    # Original final models are loaded after development diagnostics, never fitted here.
    frozen = final_models()
    x_rf_test, x_gb_test, y_test = final.load_test()
    test_features = {'random_forest': x_rf_test, 'gradient_boosting': x_gb_test}
    archived = pd.read_csv(ROOT / 'results/final_test_random_search/predictions.csv').sort_values('row')
    np.testing.assert_array_equal(y_test, archived.y_true)
    model_hashes = {}
    for name, (model, params, model_hash) in frozen.items():
        pred_train, pred_test = model.predict(features[name]), model.predict(test_features[name])
        np.testing.assert_array_equal(pred_test, archived[name])
        rows.append(diagnostics_row(name, 'D6', y, pred_train, y_test, pred_test, params, 'final_frozen_model'))
        model_hashes[MODEL_NAMES[name]] = model_hash
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'train_test_scores.csv', index=False)
    pd.DataFrame(probabilities).to_csv(output / 'development_probabilities.csv', index=False)
    means = frame[frame.scope == 'development_outer_fold'].groupby('model', sort=False)[
        ['train_accuracy', 'test_accuracy', 'accuracy_gap', 'train_macro_f1', 'test_macro_f1', 'macro_f1_gap']].mean()
    means.to_csv(output / 'development_means.csv')
    after = {p.relative_to(ROOT).as_posix(): final.digest(p) for p in paths}
    if before != after:
        raise ValueError('A source artifact changed during the diagnostic run')
    interpretation = ('Training scores are resubstitution scores on the fitted training rows; held-out '
        'scores use excluded drivers. Positive gaps are consistent with overfitting and/or cross-driver '
        'distribution shift, not proof that either alone caused the errors. Small gaps do not prove '
        'absence of overfitting or establish underfitting. No hyperparameters were retuned. D6 had '
        'already been inspected; these are descriptive supplementary diagnostics, not a fresh holdout test.')
    report = dict(scope='Supplementary fixed-model training-versus-held-out diagnostics',
        created_at_utc=final.now(), class_order=rf.CLASSES, versions=final.versions(),
        development_means=means.reset_index().to_dict(orient='records'),
        final_models=frame[frame.scope == 'final_frozen_model'].to_dict(orient='records'),
        comparison_direction='gap = training score minus held-out score',
        no_new_hyperparameter_selection=True, development_refits=15, final_model_refits=0,
        verification=verification, frozen_model_sha256=model_hashes,
        source_artifacts_unchanged=True, source_sha256=before,
        diagnostic_source_sha256_lf=final.digest(__file__, source=True),
        runtime_seconds=time.perf_counter()-started, interpretation=interpretation)
    final.write_json(output / 'report.json', report)
    lines=['# Training and held-out diagnostics', '', interpretation, '',
           '| Model | Training macro-F1 | Held-out macro-F1 | Gap |', '| --- | --- | --- | --- |']
    for name, row in means.iterrows():
        lines.append(f'| {name} | {row.train_macro_f1:.4f} | {row.test_macro_f1:.4f} | {row.macro_f1_gap:.4f} |')
    lines += ['', 'All means are unweighted across the five development folds. Training predictions '
              'are evaluated on the same four drivers used to fit that fold. Original held-out scores '
              'were reproduced exactly; Logistic Regression was verified against its saved confusion '
              'matrices because the original run did not save per-window predictions.', '',
              'Frozen final ensemble scores on D1-D5 and D6 are in train_test_scores.csv. '
              'A separate supplementary Logistic Regression final evaluation, if available, is not '
              'automatically mixed into this original-ensemble checkpoint comparison.']
    (output / 'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    plot(frame, output)
    print(means.to_string(), flush=True)


if __name__ == '__main__':
    main()
