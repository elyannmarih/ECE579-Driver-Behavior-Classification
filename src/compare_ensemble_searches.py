"""Build the D1-D5 comparison with 30 search candidates per ensemble."""
import json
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
    fig, ax = plt.subplots(figsize=(11.8, 4.5), layout='constrained')
    for (name, frame), color in zip(frames.items(), COLORS):
        ax.plot(frame.driver, frame.macro_f1, marker='o', label=name, color=color)
    ax.set(ylim=(0, 0.8), ylabel='Macro-F1', title='D1-D5: results by held-out driver')
    ax.legend()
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
              'Window-size and error analyses retain their documented six-setting GB reference configuration.']
    (OUTPUT / 'comparison.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(table.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == '__main__':
    main()
