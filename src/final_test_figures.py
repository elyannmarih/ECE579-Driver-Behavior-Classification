"""Recreate the D6 per-class recall chart from verified saved results."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results/final_test')
    source = parser.parse_args().results_dir
    rows = pd.read_csv(source / 'per_class.csv')
    labels = ['NORMAL', 'DROWSY', 'AGGRESSIVE']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(7.52, 4.54))
    x = np.arange(3)
    for offset, model, name, color in [(-.18, 'random_forest', 'Random Forest', '#4c72b0'),
                                     (.18, 'gradient_boosting', 'Gradient Boosting', '#dd8452')]:
        values = rows[rows.model == model].set_index('label').loc[labels, 'recall'].to_numpy()
        bars = ax.bar(x+offset, values, .36, color=color, label=name)
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=11)
    ax.set_xticks(x, labels)
    ax.set_ylabel('Recall')
    ax.set_ylim(0, 1)
    ax.set_title('D6: recall by class', fontsize=14, pad=12)
    ax.grid(axis='y', color='#dfe3e8', linewidth=.7)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncols=2, frameon=False)
    fig.subplots_adjust(left=.1, bottom=.21, right=.98, top=.86)
    output = source / 'figures'
    output.mkdir(exist_ok=True)
    fig.savefig(output / 'd6-recall.png', dpi=180, facecolor='white')
    plt.close(fig)
    print(output / 'd6-recall.png')


if __name__ == '__main__':
    main()
