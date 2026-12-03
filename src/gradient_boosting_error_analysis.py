"""Inspect a D5 error from the verified 30-candidate GB predictions, without fitting."""
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd

import gradient_boosting_random_search as gb
import gradient_boosting_window_sensitivity as study
import window_sensitivity as ws

ROOT = gb.ROOT
OUT = gb.OUTPUT / 'error_analysis'
FEATURES = [('ch1_std', 'Raw lateral SD (g)'), ('ch2_std', 'Raw longitudinal SD (g)'),
            ('ch4_std', 'Filtered lateral SD (g)'), ('ch5_std', 'Filtered longitudinal SD (g)'),
            ('ch4_mean', 'Filtered lateral mean (g)'), ('ch5_mean', 'Filtered longitudinal mean (g)')]
COLORS = ['#c44e52', '#4c72b0', '#55a868']
LABELS = ['DROWSY → AGGRESSIVE', 'DROWSY → DROWSY', 'AGGRESSIVE → AGGRESSIVE']


def make_figures(examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (feature, title) in zip(axes.flat, FEATURES):
        bars = ax.bar(range(3), [e['features'][feature] for e in examples], color=COLORS)
        ax.bar_label(bars, fmt='%.4f', padding=3, fontsize=9)
        ax.axhline(0, color='gray', linewidth=.5)
        ax.set_title(title)
        ax.set_xticks(range(3), [f"Row {e['row']}" for e in examples])
        ax.set_ylabel('g')
        ax.margins(y=.3)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS], LABELS,
               loc='lower center', bbox_to_anchor=(.5, .075), ncol=3, frameon=False)
    fig.suptitle('Held-out D5: one Gradient Boosting error and nearest correct examples on the same road type\n'
                 '30-candidate search; actual → predicted; zero-based CSV rows', fontsize=13)
    fig.text(.5, .025, '50-sample window summaries; population SD. Comparisons are descriptive.\n'
             'Source: UAH-DriveSet, Romera et al., ITSC 2016.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, .91))
    fig.savefig(OUT / 'feature_comparison.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    bars = ax.bar(range(3), [e['features']['ch4_mean'] for e in examples], color=COLORS, width=.62)
    ax.bar_label(bars, fmt='%.3f', padding=5, fontsize=14)
    ax.axhline(0, color='#444444', linewidth=.7)
    ax.set_xticks(range(3), ['DROWSY →\nAGGRESSIVE', 'DROWSY →\nDROWSY', 'AGGRESSIVE →\nAGGRESSIVE'], fontsize=12)
    ax.set_ylabel('Mean filtered lateral acceleration (g)', fontsize=12)
    ax.set_title('One error and two correctly classified windows', fontsize=14)
    ax.tick_params(axis='y', labelsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.margins(y=.22)
    fig.tight_layout()
    fig.savefig(OUT / 'lateral_mean_slide.png', dpi=180)
    plt.close(fig)


def main():
    sys.addaudithook(study.reject_test_access)
    # Check recorded selections and metrics independently; this performs no fits.
    runpy.run_path(str(ROOT / 'tests/verify_gradient_boosting_random_search.py'))['verify']()
    bundle, reconstruction = ws.prepare_dataset()
    windows = bundle[5]
    X, y, groups = study.inputs(windows)
    saved = pd.read_csv(gb.OUTPUT / 'predictions.csv')
    assert saved.driver.tolist() == groups.tolist()
    assert saved.y_true.tolist() == y.tolist()
    train_mask, test_mask = groups != 'D5', groups == 'D5'
    train, test = X.to_numpy()[train_mask], X.to_numpy()[test_mask]
    truth, guesses = y[test_mask], saved.loc[test_mask, 'y_pred'].to_numpy()
    session = windows['session'][test_mask]
    errors = np.flatnonzero((truth == 'DROWSY') & (guesses == 'AGGRESSIVE'))
    assert len(errors) > 0
    error = int(errors[0])
    road = str(session[error]).split('-')[-1]
    same_road = np.array([str(s).endswith('-' + road) for s in session])
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    distances = np.sqrt(np.mean(((test - test[error]) / scale) ** 2, axis=1))
    choices = [('misclassified_drowsy', error)]
    for label in ('DROWSY', 'AGGRESSIVE'):
        candidates = np.flatnonzero((truth == label) & (guesses == label) & same_road)
        assert len(candidates) > 0
        choices.append(('correct_' + label.lower(), int(candidates[np.argmin(distances[candidates])])) )
    examples = []
    for role, i in choices:
        # Check every displayed feature against the original per-window extractor.
        direct = gb.original_gb.extract_features(windows['samples'][test_mask][i])
        np.testing.assert_array_equal(direct, test[i])
        examples.append(dict(role=role, driver='D5', row=i, session=str(session[i]),
                             actual_label=str(truth[i]), predicted_label=str(guesses[i]),
                             standardized_rms_distance=float(distances[i]),
                             features=dict(zip(X.columns, map(float, test[i])))))
    feature_index = list(X.columns).index('ch4_mean')
    tail = train[:, feature_index] <= test[error, feature_index]
    tail_counts = {label: int(np.sum(tail & (y[train_mask] == label))) for label in gb.LABELS}
    folds = pd.read_csv(gb.OUTPUT / 'lodo_folds.csv', keep_default_na=False)
    fold = folds[folds.driver == 'D5'].iloc[0]
    candidate = int(fold.selected_candidate)
    files = ['predictions.csv', 'lodo_folds.csv', 'hyperparameter_inner_scores.csv',
             'hyperparameter_selection.csv', 'summary.json', 'search_manifest.json']
    evidence = dict(model='GradientBoostingClassifier', candidate_count=30, window_seconds=5,
                    training_drivers=['D1','D2','D3','D4'], held_out_driver='D5',
                    selected_candidate=candidate, parameters=gb.candidates()[candidate],
                    selection_rule='First DROWSY-to-AGGRESSIVE error in original D5 CSV order. '
                    'Comparators are the nearest correctly predicted DROWSY and AGGRESSIVE windows '
                    'on the same road type, using RMS distance across all 45 features divided by '
                    'D1-D4 population standard deviations. Ties use original CSV order. '
                    'Scaling is only for descriptive comparison, not model fitting.',
                    index_base=0, road_type=road, examples=examples,
                    training_windows=len(train), training_lateral_mean_leq_error=tail_counts,
                    drowsy_to_aggressive_count=len(errors), new_model_fits=0, d6_accessed=False,
                    reference_sha256={f:gb.digest(gb.OUTPUT/f) for f in files},
                    source_sha256_lf=gb.source_digest(Path(__file__)),
                    raw_reconstruction=reconstruction,
                    dataset_citation='Romera et al., UAH-DriveSet, ITSC 2016, doi:10.1109/ITSC.2016.7795584',
                    interpretation='Feature comparisons describe this example; they do not establish '
                    'the cause of the prediction. DROWSY is a session label, not a physiological measurement.')
    OUT.mkdir(parents=True, exist_ok=True)
    study.write_json(OUT / 'selected_examples.json', evidence)
    pd.DataFrame([dict(role=e['role'],row=e['row'],actual_label=e['actual_label'],
                       predicted_label=e['predicted_label'],**e['features']) for e in examples]).to_csv(
                           OUT/'example_features.csv',index=False)
    saved.loc[test_mask].to_csv(OUT/'d5_predictions.csv',index=False)
    make_figures(examples)
    print(json.dumps({k:evidence[k] for k in ['selected_candidate','parameters','training_lateral_mean_leq_error',
                     'drowsy_to_aggressive_count','new_model_fits']},indent=2))
    print(pd.DataFrame([dict(role=e['role'],row=e['row'],distance=e['standardized_rms_distance'],
                           lateral_mean=e['features']['ch4_mean']) for e in examples]).to_string(index=False))


if __name__ == '__main__':
    main()
