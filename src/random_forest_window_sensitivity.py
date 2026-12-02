"""Development-only RF window sensitivity; never opens D6 or final-test artifacts."""
import argparse
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import sys
import time

import numpy as np
import pandas as pd

import random_forest as rf
import window_sensitivity as ws

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/random_forest/window_sensitivity'
FILES = ['lodo_folds.csv', 'confusion_matrix.csv', 'hyperparameter_selection.csv',
         'hyperparameter_inner_scores.csv', 'predictions.csv']


def reject_test_access(event, args):
    if event not in ('open', 'os.listdir', 'os.scandir') or not args:
        return
    if isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0]).replace('\\', '/').lower()
        if re.search(r'(^|[/_-])d6([/_.-]|$)', path) or any(
            part in path for part in ('/data/test/', '/data/validation/', '/results/final_test/')
        ):
            raise PermissionError('Final-test access is forbidden in this experiment.')


def inputs_for_rf(built):
    groups = np.array([f'D{int(value)}' for value in built['driver']])
    if set(groups) != set(rf.TRAIN_DRIVERS):
        raise ValueError('Only the five development drivers are permitted.')
    if built['samples'].shape[1:] not in ((20, 9), (50, 9), (70, 9)):
        raise ValueError('Expected 20, 50 or 70 samples and nine channels.')
    return rf.extract_features(built['samples']), built['label'], groups


def save_window(seconds, outputs, elapsed):
    folder = OUTPUT / f'{seconds}s'
    folder.mkdir()
    folds, cm, selection, inner, predictions = outputs
    for name, frame in zip(FILES, [folds, pd.DataFrame(cm,
            index=[f'Actual {c}' for c in rf.CLASSES],
            columns=[f'Predicted {c}' for c in rf.CLASSES]), selection, inner, predictions]):
        frame.to_csv(folder / name, index=name == 'confusion_matrix.csv')
    meta = {'window_seconds': seconds, 'n_windows': len(predictions),
            'runtime_seconds': elapsed, 'fits': 605, 'reused_reference': False}
    (folder / 'run.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')


def figures(comparison, folds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = OUTPUT / 'figures'
    folder.mkdir(exist_ok=True)
    for metric, label in [('macro_f1', 'Macro-F1'), ('accuracy', 'Accuracy')]:
        fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
        for driver, rows in folds.groupby('driver'):
            ax.plot(rows.window_seconds, rows[metric], marker='o', label=driver)
        ax.errorbar(comparison.window_seconds, comparison[metric+'_mean'],
                    yerr=comparison[metric+'_std'], color='black', marker='s',
                    capsize=4, linewidth=2, label='Mean ± sample SD')
        ax.set(xlabel='Window length (seconds)', ylabel=label, ylim=(0, 1),
               xticks=[2, 5, 7], title=f'Random Forest: {label} on D1–D5')
        ax.legend(ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(.5, -.18))
        fig.tight_layout()
        fig.savefig(folder / f'{metric}_by_window.png')
        plt.close(fig)
    gb = pd.read_csv(ROOT / 'results/gradient_boosting/window_sensitivity/comparison_table.csv')
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    for frame, name, color, offset in [(comparison, 'Random Forest', '#4c72b0', -.06),
                                     (gb, 'Gradient Boosting', '#dd8452', .06)]:
        ax.errorbar(frame.window_seconds+offset, frame.macro_f1_mean,
                    yerr=frame.macro_f1_std, marker='o', capsize=4, color=color, label=name)
    ax.set(xlabel='Window length (seconds)', ylabel='Macro-F1', ylim=(0, 1),
           xticks=[2, 5, 7], title='D1–D5: mean macro-F1 ± sample SD')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(folder / 'model_window_comparison.png')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--uah-root', action='append')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    sys.addaudithook(reject_test_access)
    if OUTPUT.exists() and not args.resume:
        raise RuntimeError('Output exists; use --resume to continue the same experiment.')
    # Validate the unchanged reference without loading any final-test inputs.
    runpy.run_path(str(ROOT / 'tests/verify_random_forest_results.py'))
    roots = ws.dataset_roots(args.uah_root)
    found = ws.find_accelerometer_files(roots)
    ws.check_expected_files(found)
    windows, verification = ws.prepare_dataset(args.uah_root)
    input_hashes = {f'D{driver}/{session}/RAW_ACCELEROMETERS.txt': rf.file_hash(path)
                    for (driver, session), path in sorted(found.items())}
    sources = ['src/random_forest.py', 'src/window_sensitivity.py',
               'src/gradient_boosting.py', 'src/random_forest_window_sensitivity.py']
    reference = {name: rf.file_hash(ROOT / 'results/random_forest' / name)
                 for name in FILES + ['summary.json']}
    protocol = {'drivers': rf.TRAIN_DRIVERS, 'window_seconds': [2, 5, 7],
        'samples_per_window': [20, 50, 70], 'random_state': rf.RANDOM_STATE,
        'candidates_per_fold': rf.N_ITER, 'parameter_ranges': rf.PARAMETER_RANGES,
        'feature_names': rf.FEATURE_NAMES, 'class_order': rf.CLASSES,
        'selection': 'Nested LODO: three inner training drivers, one validation driver; refit on four; test fifth.',
        'status': 'Additional development-only study; original five-second final protocol unchanged.',
        'd6_used': False, 'five_second_reference_reused': True,
        'raw_sha256': input_hashes, 'reference_sha256': reference,
        'source_sha256_lf': {name: rf.file_hash(ROOT / name, True) for name in sources}}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = OUTPUT / 'protocol.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise RuntimeError('Inputs, source code or protocol changed; cannot resume.')
    else:
        manifest.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
        (OUTPUT / 'environment.json').write_text(json.dumps(ws.hardware_info(), indent=2), encoding='utf-8')
        (OUTPUT / 'preprocessing_verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    ref_dir = OUTPUT / '5s'
    if not ref_dir.exists():
        ref_dir.mkdir()
        for name in FILES:
            shutil.copyfile(ROOT / 'results/random_forest' / name, ref_dir / name)
        (ref_dir / 'run.json').write_text(json.dumps({'window_seconds': 5, 'n_windows': 5316,
            'fits': 0, 'runtime_seconds': 0, 'reused_reference': True}, indent=2), encoding='utf-8')
    for seconds in (7, 2):
        if (OUTPUT / f'{seconds}s/run.json').exists():
            print(f'{seconds}s checkpoint already complete.', flush=True)
            continue
        print(f'RF {seconds}s: nested LODO, D1–D5 only.', flush=True)
        started = time.perf_counter()
        X, y, groups = inputs_for_rf(windows[seconds])
        result = rf.lodo_eval(X, y, groups, jobs=args.jobs)
        save_window(seconds, result, time.perf_counter()-started)
    rows, fold_frames, sessions = [], [], []
    for seconds in (2, 5, 7):
        folder = OUTPUT / f'{seconds}s'
        folds = pd.read_csv(folder / 'lodo_folds.csv')
        folds['window_seconds'] = seconds
        fold_frames.append(folds)
        row = json.loads((folder / 'run.json').read_text())
        for metric in ['accuracy', 'precision', 'recall', 'macro_f1']:
            row[metric+'_mean'] = float(folds[metric].mean())
            row[metric+'_std'] = float(folds[metric].std(ddof=1))
        rows.append(row)
        sessions.append(windows[seconds]['session_counts'].assign(window_seconds=seconds))
    comparison, folds = pd.DataFrame(rows), pd.concat(fold_frames, ignore_index=True)
    comparison.to_csv(OUTPUT / 'comparison_table.csv', index=False)
    folds.to_csv(OUTPUT / 'per_driver_results.csv', index=False)
    pd.concat(sessions, ignore_index=True).to_csv(OUTPUT / 'session_window_counts.csv', index=False)
    base = folds[folds.window_seconds == 5].set_index('driver').macro_f1
    differences = []
    for seconds in (2, 7):
        delta = folds[folds.window_seconds == seconds].set_index('driver').macro_f1 - base
        differences.extend({'window_seconds': seconds, 'driver': driver,
                            'macro_f1_minus_5s': value} for driver, value in delta.items())
    pd.DataFrame(differences).to_csv(OUTPUT / 'paired_differences.csv', index=False)
    figures(comparison, folds)
    summary = {'d6_used': False, 'new_fits': 1210, 'five_second_reference_reused': True,
               'results': rows, 'paired_differences': differences,
               'dataset_citation': 'Romera et al., UAH-DriveSet, ITSC 2016.'}
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    report = 'Random Forest window sensitivity: nested LODO on D1–D5\n'
    report += 'Five-second reference reused after exact reconstruction and saved-result verification.\n'
    report += 'D6 was not accessed; no final model or final-test result was changed.\n\n'
    report += comparison.to_string(index=False) + '\n\n' + pd.DataFrame(differences).to_string(index=False) + '\n'
    (OUTPUT / 'report.txt').write_text(report, encoding='utf-8')
    print(report, flush=True)


if __name__ == '__main__':
    main()
