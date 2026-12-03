"""Build the D1-D5 comparison with 30 search candidates per ensemble."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/ensemble_comparison'
SOURCES = {'Random Forest': ROOT / 'results/random_forest',
           'Gradient Boosting': ROOT / 'results/gradient_boosting_random_search'}
COLORS = ['#3B82F6', '#E77B24']


def plot_baseline_comparison(ensembles):
    """Show all five models using the saved, verified development scores."""
    reference = ROOT / 'results/gradient_boosting/baseline_comparison.txt'
    baseline_text = reference.read_text(encoding='utf-8')
    rows = []
    for label, prefix in [('Majority-class', 'Majority-class'),
                          ('Acceleration threshold', 'Acceleration-threshold')]:
        match = re.search(re.escape(prefix) + r':[^\n]*Macro-F1\s+([\d.]+)\s+\+/-\s+([\d.]+)', baseline_text)
        if not match:
            raise ValueError(f'Missing saved baseline: {prefix}')
        rows.append(dict(model=label, macro_f1_mean=float(match[1]),
                         macro_f1_sample_sd=float(match[2]), source=reference.relative_to(ROOT).as_posix()))
    lr_path = ROOT / 'results/logistic_regression/lodo_folds.csv'
    lr = pd.read_csv(lr_path)
    assert sorted(lr.driver.tolist()) == [1, 2, 3, 4, 5]
    rows.append(dict(model='Logistic Regression', macro_f1_mean=lr.macro_f1.mean(),
                     macro_f1_sample_sd=lr.macro_f1.std(ddof=1), source=lr_path.relative_to(ROOT).as_posix()))
    for row in ensembles.itertuples(index=False):
        rows.append(dict(model=row.model, macro_f1_mean=row.macro_f1_mean,
                         macro_f1_sample_sd=row.macro_f1_sample_sd,
                         source=(SOURCES[row.model] / 'lodo_folds.csv').relative_to(ROOT).as_posix()))
    data = pd.DataFrame(rows)
    data.to_csv(OUTPUT / 'baseline_comparison.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(5)
    bars = ax.bar(x, data.macro_f1_mean, yerr=data.macro_f1_sample_sd,
                  color=['#7c8b9b'] * 3 + COLORS, width=.64, capsize=5,
                  error_kw={'elinewidth': 1.4})
    ax.bar_label(bars, labels=[f'{v:.3f}' for v in data.macro_f1_mean],
                 label_type='center', color='white', fontsize=16)
    ax.set_xticks(x, ['Majority\nclass', 'Accel.\nthreshold', 'Logistic\nRegression',
                      'Random\nForest', 'Gradient\nBoosting'], fontsize=15)
    ax.set_ylim(0, .75)
    ax.tick_params(axis='y', labelsize=14)
    ax.set_title('Macro-F1: mean ± sample SD', fontsize=19, pad=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#dfe3e8', linewidth=.7)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=.08, right=.99, bottom=.18, top=.86)
    fig.savefig(OUTPUT / 'baseline_comparison.png', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    summaries = {name: json.loads((path / 'summary.json').read_text()) for name, path in SOURCES.items()}
    assert summaries['Random Forest']['n_iter'] == summaries['Gradient Boosting']['n_candidates'] == 30
    assert summaries['Random Forest']['input_sha256'] == summaries['Gradient Boosting']['input_sha256']
    frames = {name: pd.read_csv(path / 'lodo_folds.csv').sort_values('driver') for name, path in SOURCES.items()}
    assert all(frame.driver.tolist() == ['D1', 'D2', 'D3', 'D4', 'D5'] for frame in frames.values())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, frame in frames.items():
        row = {'model': name, 'configurations_per_outer_fold': 30, 'inner_fits': 600, 'outer_refits': 5}
        for metric in ['accuracy', 'precision', 'recall', 'macro_f1']:
            row[metric+'_mean'] = frame[metric].mean()
            row[metric+'_sample_sd'] = frame[metric].std(ddof=1)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / 'model_comparison.csv', index=False)
    plot_baseline_comparison(table)
    paired = pd.DataFrame({'driver': frames['Random Forest'].driver,
                           'random_forest_macro_f1': frames['Random Forest'].macro_f1,
                           'gradient_boosting_macro_f1': frames['Gradient Boosting'].macro_f1})
    paired['gb_minus_rf'] = paired.gradient_boosting_macro_f1 - paired.random_forest_macro_f1
    paired.to_csv(OUTPUT / 'by_driver.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 4.6), layout='constrained')
    x = np.arange(2)
    bars = ax.bar(x, table.macro_f1_mean, yerr=table.macro_f1_sample_sd,
                  color=COLORS, capsize=6, width=0.55)
    ax.set(xticks=x, xticklabels=table.model, ylim=(0, 0.8), ylabel='Macro-F1',
           title='D1-D5: 30 configurations per model')
    ax.bar_label(bars, labels=[f'{v:.3f}' for v in table.macro_f1_mean], label_type='center', color='white', fontsize=14)
    ax.spines[['top', 'right']].set_visible(False)
    fig.supxlabel('Mean and sample SD across five held-out drivers; nested LODO.', fontsize=9)
    fig.savefig(OUTPUT / 'model_comparison.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11.8, 3.5), layout='constrained')
    for (name, frame), color in zip(frames.items(), COLORS):
        ax.plot(frame.driver, frame.macro_f1, marker='o', label=name, color=color)
    ax.set(ylim=(0, 0.8), ylabel='Macro-F1')
    ax.tick_params(labelsize=13)
    ax.yaxis.label.set_size(14)
    ax.legend(fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(OUTPUT / 'by_driver.png', dpi=180)
    plt.close(fig)
    lines = ['# Ensemble comparison on D1-D5', '',
             'Both models use 30 randomly sampled configurations per outer fold, seed 42, '
             'the same five-second windows and 45 feature definitions, and nested leave-one-driver-out validation. '
             'Selection maximizes unweighted mean inner macro-F1. Each model has 600 inner fits and five outer refits. '
             'The parameter spaces remain specific to each algorithm; equal candidate counts do not imply equal runtime.', '',
             '| Model | Accuracy (mean +/- sample SD) | Macro-F1 (mean +/- sample SD) |',
             '| --- | --- | --- |']
    for row in rows:
        lines.append(f'| {row["model"]} | {row["accuracy_mean"]:.4f} +/- {row["accuracy_sample_sd"]:.4f} '
                     f'| {row["macro_f1_mean"]:.4f} +/- {row["macro_f1_sample_sd"]:.4f} |')
    lines += ['', '## By driver', '', '| Driver | RF macro-F1 | GB macro-F1 | GB minus RF |', '| --- | --- | --- | --- |']
    for row in paired.itertuples(index=False):
        lines.append(f'| {row.driver} | {row.random_forest_macro_f1:.4f} | {row.gradient_boosting_macro_f1:.4f} | {row.gb_minus_rf:+.4f} |')
    lines += ['', '## Reproduction', '',
              '`python -B src/gradient_boosting_random_search.py --jobs 6`', '',
              '`python -B tests/verify_random_forest_results.py`', '',
              '`python -B tests/verify_gradient_boosting_random_search.py`', '',
              '`python -B src/compare_ensemble_searches.py`', '',
              'The search runner requires an empty output directory. For a separate reproduction use '
              '`--output-dir results/gradient_boosting_random_search_reproduction`.', '',
              '## Evaluation scope', '',
              'This experiment uses only D1-D5. The corresponding final comparison on D6 is saved separately in '
              '`results/final_test_random_search/`, using 30-candidate GB selection on D1-D5 and the unchanged RF model. '
              'D6 was previously evaluated with six-setting GB; the original results remain archived in `results/final_test/`. '
              'The window study in `results/gradient_boosting_random_search/window_sensitivity/` also uses 30 GB candidates. '
              'The concrete error example in `results/gradient_boosting_random_search/error_analysis/` '
              'uses saved held-out D5 predictions from the same 30-candidate GB procedure.']
    (OUTPUT / 'comparison.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(table.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == '__main__':
    main()
