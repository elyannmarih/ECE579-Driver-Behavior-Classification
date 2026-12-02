"""Compare saved D1-D5 sensitivity results; no model fitting or test-data access."""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from random_forest_window_sensitivity import reject_test_access

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.addaudithook(reject_test_access)
    folder = ROOT / 'results/random_forest/window_sensitivity'
    rf = pd.read_csv(folder / 'per_driver_results.csv')
    gb = pd.read_csv(ROOT / 'results/gradient_boosting/window_sensitivity/per_driver_results.csv')
    colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9']
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6), dpi=180, sharex=True, sharey=True)
    for ax, frame, name in zip(axes, [rf, gb], ['Random Forest', 'Gradient Boosting']):
        for i, color in enumerate(colors, 1):
            driver = f'D{i}' if name == 'Random Forest' else i
            rows = frame[frame.driver == driver].sort_values('window_seconds')
            assert rows.window_seconds.tolist() == [2, 5, 7]
            ax.plot(rows.window_seconds, rows.macro_f1, marker='o', color=color, label=f'D{i}')
        ax.set(title=name, ylabel='Macro-F1', ylim=(0, 1), xticks=[2, 5, 7])
        ax.grid(axis='y', alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1].set_xlabel('Window length (seconds)')
    axes[-1].legend(ncol=5, frameon=False, loc='upper center', bbox_to_anchor=(.5, -.24))
    fig.suptitle('D1–D5: window-size sensitivity by held-out driver')
    fig.tight_layout()
    fig.savefig(folder / 'figures/per_driver_model_comparison.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
