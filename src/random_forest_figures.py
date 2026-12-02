"""Recreate the RF/GB slide charts from the verified saved model results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/random_forest/figures"
RF = ROOT / "results/random_forest"
GB = ROOT / "results/gradient_boosting"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rf = pd.read_csv(RF / "lodo_folds.csv")
    gb = pd.read_csv(GB / "lodo_folds.csv")
    rf_driver = "test_driver" if "test_driver" in rf else "driver"
    rf["driver_number"] = rf[rf_driver].astype(str).str.replace("D", "", regex=False).astype(int)
    rf = rf.sort_values("driver_number")
    gb = gb.sort_values("driver")
    assert rf.driver_number.tolist() == [1, 2, 3, 4, 5]
    assert gb.driver.tolist() == [1, 2, 3, 4, 5]
    f1_col = "macro_f1" if "macro_f1" in rf else "macro-f1"
    rf_f1 = rf[f1_col].to_numpy()
    gb_f1 = gb.macro_f1.to_numpy()
    acc, acc_sd = rf.accuracy.mean(), rf.accuracy.std(ddof=1)
    f1, f1_sd = rf[f1_col].mean(), rf[f1_col].std(ddof=1)
    cm_df = pd.read_csv(RF / "confusion_matrix.csv", index_col=0)
    labels = ["NORMAL", "DROWSY", "AGGRESSIVE"]
    # Output contract: explicitly labeled axes, fixed N-D-A order.
    assert all(label in str(axis).upper() for label, axis in zip(labels, cm_df.index))
    assert all(label in str(axis).upper() for label, axis in zip(labels, cm_df.columns))
    cm = cm_df.to_numpy(dtype=int)
    assert cm.shape == (3, 3) and cm.sum() == 5316
    recall = cm.diagonal() / cm.sum(axis=1)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    names = ["Majority", "Threshold", "Logistic\nRegression", "Random\nForest", "Gradient\nBoosting"]
    # Reference baseline means/SDs: results/gradient_boosting/baseline_comparison.txt.
    means = [.1997, .3672, .4506, f1, gb.macro_f1.mean()]
    deviations = [.0034, .0583, .0705, f1_sd, gb.macro_f1.std(ddof=1)]
    fig, ax = plt.subplots(figsize=(7.52, 4.54))
    xs = np.arange(5)
    ax.bar(xs, means, color=["#7c8b9b"] * 3 + ["#4c72b0", "#dd8452"], width=.62,
           yerr=deviations, capsize=4, error_kw={"elinewidth": 1.2})
    ax.set_xticks(xs, names)
    ax.set_ylim(0, .75)
    ax.set_yticks(np.arange(0, .71, .1))
    ax.set_ylabel("Macro-F1")
    ax.set_title("D1–D5: mean macro-F1 ± sample SD", fontsize=13, pad=12)
    ax.grid(axis="y", color="#dfe3e8", linewidth=.7)
    ax.set_axisbelow(True)
    for x, mean, sd in zip(xs, means, deviations):
        ax.text(x, mean + sd + .014, f"{mean:.3f}", ha="center", va="bottom", fontsize=10)
    fig.subplots_adjust(left=.10, bottom=.17, right=.98, top=.86)
    comparison = OUT / "model-comparison.png"
    fig.savefig(comparison, dpi=180, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.9, 4.9))
    xs = np.arange(5)
    width = .36
    bars_rf = ax.bar(xs-width/2, rf_f1, width, label="Random Forest", color="#4c72b0")
    bars_gb = ax.bar(xs+width/2, gb_f1, width, label="Gradient Boosting", color="#dd8452")
    ax.bar_label(bars_rf, fmt="%.3f", padding=3, fontsize=11)
    ax.bar_label(bars_gb, fmt="%.3f", padding=3, fontsize=11)
    ax.set_xticks(xs, [f"D{i}" for i in range(1, 6)])
    ax.set_ylim(0, max(.75, max(rf_f1.max(), gb_f1.max())+.1))
    ax.set_ylabel("Macro-F1")
    ax.set_title("Nested LODO, 5-second windows", fontsize=13, pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.10), ncols=2, frameon=False)
    ax.grid(axis="y", color="#e4e7eb", linewidth=.6)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=.10, bottom=.18, right=.98, top=.88)
    by_driver = OUT / "by-driver.png"
    fig.savefig(by_driver, dpi=180, facecolor="white")
    plt.close(fig)


    print(comparison)
    print(by_driver)


if __name__ == "__main__":
    main()
