"""Post-presentation ROC/PR and conditional block-bootstrap diagnostics.

Reuse selected settings; reproduce every saved hard prediction before analysis.
No search, threshold tuning, or changes to the primary experiments are performed.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.model_selection import ParameterSampler

import final_test as final
import gradient_boosting_random_search as gb
import prepare_inputs as prep
import random_forest as rf
import window_sensitivity as ws

ROOT = rf.ROOT
OUTPUT = ROOT / 'results/supplementary_evaluation'
LABELS = rf.CLASSES
DRIVERS = rf.TRAIN_DRIVERS
NAMES = {'random_forest': 'Random Forest', 'gradient_boosting': 'Gradient Boosting'}
COLORS = {'random_forest': '#3B82F6', 'gradient_boosting': '#E77B24'}
SOURCES = {'random_forest': ROOT / 'results/random_forest',
           'gradient_boosting': ROOT / 'results/gradient_boosting_random_search'}
BLOCKS = (3, 6, 12)  # 15, 30, 60 nominal seconds; fixed before diagnostics.
MAIN_BLOCK = 6
REPLICATES = 5000
SEED = 42


def json_read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def probability_columns(model, X):
    """Never assume the estimator's alphabetical order equals report order."""
    if set(model.classes_) != set(LABELS):
        raise ValueError('Expected all three classes.')
    p = model.predict_proba(X)[:, [list(model.classes_).index(c) for c in LABELS]]
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid probabilities.')
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12)
    # Keep estimator.predict for its native tie-breaking convention.
    return p, model.predict(X)


def verified_sessions(roots, split, frames):
    """Match raw-session blocks to processed CSV rows before assigning trip IDs."""
    found = prep.discover(roots, split)
    metadata, raw_hashes = [], {}
    for driver, frame in frames.items():
        offset = 0
        sessions = sorted((s, p) for (d, s), p in found.items() if f'D{d}' == driver)
        for number, (session, path) in enumerate(sessions, 1):
            rows, info = prep.session_rows(path, session)
            end = offset + len(rows)
            # Match original sample strings, labels and order, not just row counts.
            pd.testing.assert_frame_equal(frame.iloc[offset:end][['data', 'label']].reset_index(drop=True),
                                          pd.DataFrame(rows), check_dtype=False)
            metadata.extend(dict(driver=driver, row=r, session=number, y_true=info['label'])
                            for r in range(offset, end))
            raw_hashes[f'{driver}/session_{number}'] = info['raw_sha256']
            offset = end
        if offset != len(frame):
            raise ValueError('Session mapping did not cover all windows.')
    return pd.DataFrame(metadata), raw_hashes


def fixed_parameters(name, driver):
    selected = pd.read_csv(SOURCES[name] / 'hyperparameter_selection.csv')
    row = selected[(selected.held_out_driver == driver) & selected.selected]
    if len(row) != 1:
        raise ValueError('Expected one previously selected configuration.')
    candidate = int(row.iloc[0].candidate)
    candidates = (gb.native(list(ParameterSampler(rf.parameter_distributions(), n_iter=30, random_state=42)))
                  if name == 'random_forest' else json_read(SOURCES[name] / 'search_manifest.json')['candidates'])
    return candidate, candidates[candidate]


def outer_masks(groups, driver):
    if set(groups) != set(DRIVERS) or driver not in DRIVERS:
        raise ValueError('Exactly D1-D5 are required for development.')
    train, test = groups != driver, groups == driver
    if driver in set(groups[train]) or set(groups[test]) != {driver}:
        raise AssertionError('Held-out driver entered training.')
    return train, test


def recover_probabilities(output, roots):
    if (output / 'probabilities.csv').exists():
        raise FileExistsError('Saved probabilities exist; use analyze or a new output directory.')
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    protected_paths = []
    for folder in [*SOURCES.values(), ROOT / 'results/final_test_random_search', ROOT / 'results/final_test']:
        protected_paths.extend(p for p in folder.glob('*') if p.is_file())
    original_hashes = {p.relative_to(ROOT).as_posix(): final.digest(p) for p in protected_paths}
    for name, directory in SOURCES.items():
        summary = json_read(directory / 'summary.json')
        if summary['sklearn_version'] != final.versions()['sklearn']:
            raise ValueError('Use the archived scikit-learn version.')
        for path, expected in summary['input_sha256'].items():
            if final.digest(ROOT / path) != expected:
                raise ValueError(f'Changed training input: {path}')
    frames = {d: pd.read_csv(rf.find_files(d)) for d in DRIVERS}
    metadata, raw_hashes = verified_sessions(roots, 'development', frames)
    windows = np.stack([rf.parse_window(cell) for d in DRIVERS for cell in frames[d].data])
    y, groups = metadata.y_true.to_numpy(), metadata.driver.to_numpy()
    xr, xg = final.features(windows)
    features = dict(random_forest=xr, gradient_boosting=xg)
    output_rows, fits = [], []
    for name, X in features.items():
        archived = pd.read_csv(SOURCES[name] / 'predictions.csv')
        for driver in DRIVERS:
            train, test = outer_masks(groups, driver)
            candidate, params = fixed_parameters(name, driver)
            estimator = (RandomForestClassifier(**params, random_state=42, n_jobs=1)
                         if name == 'random_forest' else GradientBoostingClassifier(**params, random_state=42))
            print(f'Recovering {NAMES[name]} probabilities for held-out {driver}', flush=True)
            estimator.fit(X.loc[train], y[train])
            prob, pred = probability_columns(estimator, X.loc[test])
            expected = archived[archived.driver == driver].sort_values('row')
            part = metadata.loc[test].copy()
            np.testing.assert_array_equal(part.row, expected.row)
            np.testing.assert_array_equal(part.y_true, expected.y_true)
            np.testing.assert_array_equal(pred, expected.y_pred)
            part['model'], part['y_pred'] = name, pred
            for j, label in enumerate(LABELS):
                part[f'p_{label}'] = prob[:, j]
            output_rows.append(part)
            fits.append(dict(model=name, test_driver=driver, train_drivers=sorted(set(groups[train])),
                             candidate=candidate, parameters=params, original_predictions_match=True))
    # D6 is opened only after all development refits; no fitting occurs below.
    summary = json_read(ROOT / 'results/final_test_random_search/summary.json')
    if final.digest(final.TEST_PATH) != summary['test_input_sha256']:
        raise ValueError('Changed final input.')
    d6 = pd.read_csv(final.TEST_PATH)
    d6_meta, d6_hashes = verified_sessions(roots, 'final', {'D6': d6})
    raw_hashes.update(d6_hashes)
    xrf, xgb, truth = final.load_test()
    np.testing.assert_array_equal(d6_meta.y_true, truth)
    archived = pd.read_csv(ROOT / 'results/final_test_random_search/predictions.csv')
    old = json_read(ROOT / 'results/final_test/frozen_protocol.json')
    new = json_read(ROOT / 'results/final_test_random_search/frozen_protocol.json')
    checkpoints = {
        'random_forest': (ROOT / 'data/final_models/random_forest.pkl', old['model_sha256']['random_forest']),
        'gradient_boosting': (ROOT / 'data/final_models_random_search/gradient_boosting.pkl', new['model_sha256']),
    }
    for (name, X) in [('random_forest', xrf), ('gradient_boosting', xgb)]:
        path, digest = checkpoints[name]
        if final.digest(path) != digest:
            raise ValueError(f'Changed frozen checkpoint: {name}')
        with path.open('rb') as stream:
            estimator = pickle.load(stream)
        prob, pred = probability_columns(estimator, X)
        np.testing.assert_array_equal(truth, archived.y_true)
        np.testing.assert_array_equal(pred, archived[name])
        part = d6_meta.copy()
        part['model'], part['y_pred'] = name, pred
        for j, label in enumerate(LABELS):
            part[f'p_{label}'] = prob[:, j]
        output_rows.append(part)
    result = pd.concat(output_rows, ignore_index=True)
    result.to_csv(output / 'probabilities.csv', index=False)
    if original_hashes != {p: final.digest(ROOT / p) for p in original_hashes}:
        raise AssertionError('A primary result was modified.')
    final.write_json(output / 'recovery.json', dict(
        created_at_utc=final.now(), versions=final.versions(), runtime_seconds=time.perf_counter()-started,
        scope='Supplementary post-presentation analysis; D6 previously inspected; no new selection or threshold tuning.',
        development_fits=fits, final_checkpoint_sha256={k: v[1] for k, v in checkpoints.items()},
        original_result_sha256=original_hashes, raw_session_sha256=raw_hashes,
        input_sha256={**json_read(SOURCES['random_forest'] / 'summary.json')['input_sha256'],
                      final.TEST_PATH.relative_to(ROOT).as_posix(): summary['test_input_sha256']},
        all_original_predictions_match=True, probabilities_sha256=final.digest(output / 'probabilities.csv')))
    return result


def circular_session_indices(sessions, block, replicates, rng):
    """Preserve trip lengths; circular blocks wrap only within the same trip."""
    sessions = np.asarray(sessions)
    if block < 1 or replicates < 1 or len(sessions) == 0:
        raise ValueError('Positive sizes and nonempty sessions are required.')
    indices = []
    for session in pd.unique(sessions):
        ids = np.flatnonzero(sessions == session)
        if not np.all(np.diff(ids) == 1):
            raise ValueError('Session rows must be consecutive and ordered.')
        if block > len(ids):
            raise ValueError('Block is longer than a session.')
        starts = rng.integers(len(ids), size=(replicates, int(np.ceil(len(ids)/block))))
        sampled = (starts[:, :, None] + np.arange(block)) % len(ids)
        indices.append(ids[sampled.reshape(replicates, -1)[:, :len(ids)]])
    return np.concatenate(indices, axis=1)


def macro_f1_from_codes(y, pred, indices):
    """Vectorized confusion counts; same equal-class definition as sklearn."""
    codes = (np.asarray(y)*3 + np.asarray(pred))[indices]
    counts = np.stack([(codes == i).sum(axis=1) for i in range(9)], axis=1).reshape(-1, 3, 3)
    numerator = 2*np.diagonal(counts, axis1=1, axis2=2)
    denominator = counts.sum(axis=1) + counts.sum(axis=2)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0).mean(axis=1)


def analyze(output):
    recovery = json_read(output / 'recovery.json')
    if final.digest(output / 'probabilities.csv') != recovery['probabilities_sha256']:
        raise ValueError('Probability artifact has changed.')
    data = pd.read_csv(output / 'probabilities.csv', float_precision='round_trip')
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    rows, curve_rows = [], []
    for (driver, name), part in data.groupby(['driver', 'model'], sort=False):
        for label in LABELS:
            truth = (part.y_true == label).astype(int).to_numpy()
            prob = part[f'p_{label}'].to_numpy()
            rows.append(dict(driver=driver, model=name, label=label, n=len(part), prevalence=float(truth.mean()),
                             roc_auc=roc_auc_score(truth, prob), average_precision=average_precision_score(truth, prob)))
            fpr, tpr, _ = roc_curve(truth, prob)
            precision, recall, _ = precision_recall_curve(truth, prob)
            for kind, x, y in [('roc', fpr, tpr), ('precision_recall', recall, precision)]:
                curve_rows.extend(dict(driver=driver, model=name, label=label, curve=kind, point=i, x=a, y=b)
                                  for i, (a, b) in enumerate(zip(x, y)))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / 'probability_metrics.csv', index=False)
    curves = pd.DataFrame(curve_rows)
    curves.to_csv(output / 'curve_points.csv', index=False)
    macro = metrics.groupby(['driver', 'model'])[['roc_auc', 'average_precision']].mean().reset_index()
    macro.to_csv(output / 'macro_probability_metrics.csv', index=False)
    # Plots retain separate curves for each driver: no pooled cross-model scores.
    for driver in DRIVERS + ['D6']:
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), layout='constrained')
        for j, label in enumerate(LABELS):
            for i, kind in enumerate(['roc', 'precision_recall']):
                ax = axes[i, j]
                for name in NAMES:
                    c = curves[(curves.driver == driver) & (curves.model == name) &
                               (curves.label == label) & (curves.curve == kind)]
                    m = metrics[(metrics.driver == driver) & (metrics.model == name) & (metrics.label == label)].iloc[0]
                    score = m.roc_auc if kind == 'roc' else m.average_precision
                    ax.plot(c.x, c.y, color=COLORS[name], linewidth=1.7,
                            label=f'{NAMES[name]} ({"AUC" if kind == "roc" else "AP"} {score:.3f})',
                            drawstyle='default' if kind == 'roc' else 'steps-post')
                if kind == 'roc':
                    ax.plot([0, 1], [0, 1], color='#9CA3AF', linestyle='--', linewidth=.8)
                else:
                    ax.axhline(m.prevalence, color='#9CA3AF', linestyle='--', linewidth=.8)
                ax.set(xlim=(0, 1), ylim=(0, 1.02), title=f'{label} vs. rest' if i == 0 else '',
                       xlabel='False-positive rate' if i == 0 else 'Recall',
                       ylabel='True-positive rate' if i == 0 else 'Precision')
                ax.legend(fontsize=7, loc='lower right' if i == 0 else 'lower left')
                ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'{driver}: ROC and precision–recall', fontsize=15)
        fig.savefig(figures / f'{driver.lower()}_roc_precision_recall.png', dpi=180)
        plt.close(fig)
    intervals, paired = [], []
    for driver in DRIVERS + ['D6']:
        parts = {n: data[(data.driver == driver) & (data.model == n)].sort_values('row') for n in NAMES}
        first = parts['random_forest']
        for part in parts.values():
            np.testing.assert_array_equal(part[['row', 'session', 'y_true']], first[['row', 'session', 'y_true']])
        truth = np.array([LABELS.index(v) for v in first.y_true])
        pred = {n: np.array([LABELS.index(v) for v in p.y_pred]) for n, p in parts.items()}
        for block in BLOCKS:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, int(driver[1:]), block]))
            samples = {n: [] for n in NAMES}
            for batch in range(0, REPLICATES, 100):
                indices = circular_session_indices(first.session.to_numpy(), block, min(100, REPLICATES-batch), rng)
                for name in NAMES:
                    samples[name].extend(macro_f1_from_codes(truth, pred[name], indices))
            for name in NAMES:
                score = macro_f1_from_codes(truth, pred[name], np.arange(len(truth))[None, :])[0]
                low, high = np.quantile(samples[name], [.025, .975])
                intervals.append(dict(driver=driver, model=name, block_windows=block, block_seconds_nominal=block*5,
                                      n_windows=len(truth), n_sessions=first.session.nunique(), macro_f1=score,
                                      lower_95=low, upper_95=high, bootstrap_sd=np.std(samples[name], ddof=1)))
            delta = np.asarray(samples['gradient_boosting']) - np.asarray(samples['random_forest'])
            lo, hi = np.quantile(delta, [.025, .975])
            paired.append(dict(driver=driver, block_windows=block, gb_minus_rf_lower_95=lo, gb_minus_rf_upper_95=hi))
    intervals = pd.DataFrame(intervals)
    intervals.to_csv(output / 'macro_f1_intervals.csv', index=False)
    pd.DataFrame(paired).to_csv(output / 'paired_conditional_intervals.csv', index=False)
    selected = intervals[intervals.block_windows == MAIN_BLOCK]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    for offset, name in zip([-.06, .06], NAMES):
        part = selected[(selected.model == name) & selected.driver.isin(DRIVERS)].set_index('driver').loc[DRIVERS]
        x = np.arange(5)+offset
        # Draw actual endpoints rather than forcing intervals to contain point estimates.
        ax.vlines(x, part.lower_95, part.upper_95, color=COLORS[name], linewidth=1.5)
        ax.plot(x, part.macro_f1, 'o-', color=COLORS[name], label=NAMES[name])
        for edge in [part.lower_95, part.upper_95]:
            ax.plot(x, edge, '_', color=COLORS[name], markersize=9)
    ax.set(xticks=np.arange(5), xticklabels=DRIVERS, ylim=(0, .85), ylabel='Macro-F1',
           title='D1–D5: results by driver with conditional 95% intervals')
    ax.legend(frameon=False, loc='upper right')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.2)
    fig.text(.5, .015, '5,000 within-trip circular block resamples (30 s). Fixed models and recorded trips; not across-driver uncertainty.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(figures / 'by_driver_with_uncertainty.png', dpi=180)
    plt.close(fig)
    summary_rows = []
    for name in NAMES:
        dev = macro[(macro.model == name) & macro.driver.isin(DRIVERS)]
        d6 = macro[(macro.model == name) & (macro.driver == 'D6')].iloc[0]
        summary_rows.append(dict(model=NAMES[name], development_roc_auc_mean=dev.roc_auc.mean(),
                                 development_roc_auc_sd=dev.roc_auc.std(ddof=1),
                                 development_ap_mean=dev.average_precision.mean(),
                                 development_ap_sd=dev.average_precision.std(ddof=1),
                                 d6_macro_roc_auc=d6.roc_auc, d6_macro_ap=d6.average_precision))
    pd.DataFrame(summary_rows).to_csv(output / 'summary_metrics.csv', index=False)
    final.write_json(output / 'analysis_protocol.json', dict(
        created_at_utc=final.now(), n_replicates=REPLICATES, random_seed=SEED,
        bootstrap='Within-trip circular block bootstrap; paired model resamples; percentile 2.5/97.5.',
        primary_block_windows=MAIN_BLOCK, sensitivity_block_windows=list(BLOCKS),
        block_choice='30 nominal seconds specified before diagnostics; heuristic, not an estimated dependence horizon. Sensitivity: 15 and 60 seconds.',
        limitations='Exploratory approximate intervals conditional on fixed models, recorded trips and class mix. '
        'No refitting or trip/driver resampling; not uncertainty for new drivers or a test of universal superiority. '
        'Circular wrapping joins each trip end to its own start. Local stationarity/short-range dependence are assumptions; '
        'longer-range dependence and session-label errors are not quantified. D6 nominal time includes the documented timestamp anomaly.',
        probability_metrics='One-vs-rest ROC-AUC and average precision (AP, non-interpolated PR summary). '
        'Macro average over classes per driver, then equal-driver mean/sample SD on D1-D5; no pooled cross-fold ranking.',
        no_threshold_selection=True, no_hyperparameter_selection=True, primary_results_unchanged=True,
        source_sha256_lf=final.digest(__file__, source=True),
        probabilities_sha256=final.digest(output / 'probabilities.csv'), summary=summary_rows))
    print(pd.DataFrame(summary_rows).to_string(index=False), flush=True)
    print(selected[['driver', 'model', 'macro_f1', 'lower_95', 'upper_95']].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['recover', 'analyze', 'all'])
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--uah-root', action='append')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if not out.is_relative_to(ROOT / 'results'):
        parser.error('Output must be under results/.')
    if args.phase in ['recover', 'all']:
        recover_probabilities(out, ws.dataset_roots(args.uah_root))
    if args.phase in ['analyze', 'all']:
        analyze(out)


if __name__ == '__main__':
    main()
