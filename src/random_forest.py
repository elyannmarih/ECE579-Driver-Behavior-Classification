"""Random Forest with nested leave-one-driver-out selection on D1-D5.

Preserves the original 45 features and 30-candidate random search.
D6 is reserved for final testing and is never loaded by this script.
"""
import argparse
import ast
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import randint
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, make_scorer
from sklearn.model_selection import LeaveOneGroupOut, RandomizedSearchCV

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "train"
RESULTS_DIR = ROOT / "results" / "random_forest"
TRAIN_DRIVERS = ["D1", "D2", "D3", "D4", "D5"]
# Output order matches GB; original stats-major feature order is unchanged.
CLASSES = ["NORMAL", "DROWSY", "AGGRESSIVE"]
SIGNALS = ["ACC_X", "ACC_Y", "ACC_Z", "ACC_X_KF", "ACC_Y_KF", "ACC_Z_KF", "ROLL", "PITCH", "YAW"]
STAT_NAMES = ["MEAN", "STD", "MIN", "MAX", "PEAK_ABS"]
FEATURE_NAMES = [f"{signal}_{stat}" for stat in STAT_NAMES for signal in SIGNALS]
RANDOM_STATE = 42
N_ITER = 30
PARAMETER_RANGES = {
    "n_estimators": [100, 499], "max_depth": [3, 14],
    "min_samples_split": [2, 9], "min_samples_leaf": [1, 4],
    "max_features": ["sqrt", "log2", 0.5], "class_weight": [None, "balanced"],
}


def parameter_distributions():
    return {
        "n_estimators": randint(100, 500), "max_depth": randint(3, 15),
        "min_samples_split": randint(2, 10), "min_samples_leaf": randint(1, 5),
        "max_features": ["sqrt", "log2", 0.5], "class_weight": [None, "balanced"],
    }


def find_files(driver, root=TRAIN_DIR):
    if driver not in TRAIN_DRIVERS:
        raise ValueError("Only development drivers D1-D5 may be loaded.")
    path = Path(root) / f"{driver}traindata50.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def parse_window(cell):
    window = np.array([line.split() for line in ast.literal_eval(cell)], dtype=float)
    if window.shape != (50, 9) or not np.isfinite(window).all():
        raise ValueError("Each window must contain 50 x 9 finite samples.")
    return window


def load_driver(path, driver):
    frame = pd.read_csv(path)
    windows = np.stack([parse_window(cell) for cell in frame["data"]])
    labels = frame["label"].str.strip().str.upper().to_numpy()
    if not set(labels).issubset(CLASSES):
        raise ValueError(f"Unexpected labels for {driver}")
    return windows, labels, np.full(len(labels), driver)


def extract_features(w):
    # All channel means, then all stds, minima, maxima and absolute peaks.
    feats = [w.mean(axis=1), w.std(axis=1), w.min(axis=1), w.max(axis=1), np.abs(w).max(axis=1)]
    return pd.DataFrame(np.concatenate(feats, axis=1), columns=FEATURE_NAMES)


def classification_scores(y_true, y_pred):
    scores = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for name, metric in [("precision", precision_score), ("recall", recall_score), ("macro_f1", f1_score)]:
        scores[name] = float(metric(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0))
    for label, score in zip(CLASSES, f1_score(y_true, y_pred, average=None, labels=CLASSES, zero_division=0)):
        scores[f"f1_{label.lower()}"] = float(score)
    return scores


def hyperparameter_tuning(X, y, groups, jobs=4):
    search = RandomizedSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        param_distributions=parameter_distributions(), n_iter=N_ITER,
        cv=LeaveOneGroupOut(),
        scoring=make_scorer(f1_score, average="macro", labels=CLASSES, pos_label=None, zero_division=0),
        n_jobs=jobs, pre_dispatch=jobs, random_state=RANDOM_STATE,
        refit=True, error_score="raise",
    )
    search.fit(X, y, groups=groups)
    return search


def lodo_eval(X, y, groups, jobs=4):
    if set(groups) != set(TRAIN_DRIVERS):
        raise ValueError("Evaluation requires exactly D1-D5.")
    folds, selections, inner_scores, predictions = [], [], [], []
    for test_driver in TRAIN_DRIVERS:
        started = time.perf_counter()
        train_mask, test_mask = groups != test_driver, groups == test_driver
        train_groups = groups[train_mask]
        print(f"Outer {test_driver}: selecting {N_ITER} candidates on {sorted(set(train_groups))}", flush=True)
        search = hyperparameter_tuning(X.loc[train_mask], y[train_mask], train_groups, jobs)
        # Search refits its chosen configuration on these four drivers only.
        pred = search.best_estimator_.predict(X.loc[test_mask])
        metrics = classification_scores(y[test_mask], pred)
        folds.append({
            "driver": test_driver, "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
            **search.best_params_, "inner_macro_f1": float(search.best_score_), **metrics,
            "runtime_seconds": time.perf_counter() - started,
        })
        inner_drivers = sorted(set(train_groups))  # LeaveOneGroupOut split order.
        for candidate, params in enumerate(search.cv_results_["params"]):
            selections.append({
                "held_out_driver": test_driver, "candidate": candidate, **params,
                "mean_inner_macro_f1": float(search.cv_results_["mean_test_score"][candidate]),
                "selected": candidate == search.best_index_,
            })
            for split, val_driver in enumerate(inner_drivers):
                inner_scores.append({
                    "held_out_driver": test_driver, "inner_val_driver": val_driver,
                    "candidate": candidate, **params,
                    "macro_f1": float(search.cv_results_[f"split{split}_test_score"][candidate]),
                })
        predictions.extend({"driver": test_driver, "row": row, "y_true": truth, "y_pred": prediction}
                           for row, (truth, prediction) in enumerate(zip(y[test_mask], pred)))
        print(f"  {test_driver}: {search.best_params_}; accuracy={metrics['accuracy']:.6f}, macro-F1={metrics['macro_f1']:.6f}; {folds[-1]['runtime_seconds']:.1f}s", flush=True)
    predictions = pd.DataFrame(predictions)
    cm = confusion_matrix(predictions.y_true, predictions.y_pred, labels=CLASSES)
    return pd.DataFrame(folds), cm, pd.DataFrame(selections), pd.DataFrame(inner_scores), predictions


def file_hash(path, normalize_lf=False):
    content = Path(path).read_bytes()
    if normalize_lf:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def save_results(folds, cm, selection, inner, predictions, input_paths, runtime_seconds, jobs, output_dir=RESULTS_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cm_frame = pd.DataFrame(cm, index=[f"Actual {c}" for c in CLASSES], columns=[f"Predicted {c}" for c in CLASSES])
    for filename, frame in [("lodo_folds.csv", folds), ("hyperparameter_selection.csv", selection),
                            ("hyperparameter_inner_scores.csv", inner), ("predictions.csv", predictions)]:
        frame.to_csv(output_dir / filename, index=False)
    cm_frame.to_csv(output_dir / "confusion_matrix.csv")
    summary = {
        "model": "RandomForestClassifier", "python_version": platform.python_version(),
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__, "sklearn_version": sklearn.__version__,
        "platform": platform.platform(), "runtime_seconds": runtime_seconds,
        "runtime_minutes": runtime_seconds / 60, "search_jobs": jobs, "estimator_jobs": 1,
        "drivers_evaluated": TRAIN_DRIVERS, "d6_used": False, "class_order": CLASSES,
        "n_windows": len(predictions), "window": "5-second (50 samples x 9 channels)",
        "feature_names": FEATURE_NAMES, "n_features": len(FEATURE_NAMES),
        "feature_description": "Stats-major: per-channel mean, population std, min, max, peak absolute value; each window separately.",
        "n_iter": N_ITER, "random_state": RANDOM_STATE, "parameter_ranges_inclusive": PARAMETER_RANGES,
        "selection_rule": "Nested LODO: select by mean inner macro-F1 across four training drivers; ties use first sampled candidate. Refit on four, evaluate fifth.",
        "files_used": [str(p.relative_to(ROOT)).replace("\\", "/") for p in input_paths],
        "input_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): file_hash(p) for p in input_paths},
        "source_sha256_lf": file_hash(__file__, normalize_lf=True),
        "source_hash_rule": "SHA256 of src/random_forest.py bytes after CRLF-to-LF normalization",
        "folds": folds.astype(object).where(pd.notna(folds), None).to_dict(orient="records"),
    }
    lines = ["Random Forest - nested LODO (D1-D5)", summary["selection_rule"],
             "D6 was not used. The original results/random_forest_result.txt is a historical non-nested result.",
             "Mean +/- sample SD across held-out drivers (ddof=1):"]
    for metric in ["accuracy", "precision", "recall", "macro_f1"]:
        mean, std = float(folds[metric].mean()), float(folds[metric].std(ddof=1))
        summary[f"{metric}_mean"], summary[f"{metric}_std"] = mean, std
        lines.append(f"{metric}: {mean:.6f} +/- {std:.6f}")
    lines.extend(["", folds.to_string(index=False), "", "Confusion matrix (rows actual, columns predicted):", cm_frame.to_string(),
                  f"Total runtime including loading: {runtime_seconds / 60:.2f} minutes"])
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    report = "\n".join(lines) + "\n"
    (output_dir / "report.txt").write_text(report, encoding="utf-8")
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="Parallel search fits (1-6, default 4); each forest uses one worker.")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 6:
        parser.error("--jobs must be between 1 and 6")
    started = time.perf_counter()
    paths = [find_files(d) for d in TRAIN_DRIVERS]
    loaded = [load_driver(path, driver) for path, driver in zip(paths, TRAIN_DRIVERS)]
    X = extract_features(np.concatenate([part[0] for part in loaded]))
    y = np.concatenate([part[1] for part in loaded])
    groups = np.concatenate([part[2] for part in loaded])
    print(f"Loaded {len(y)} windows with {X.shape[1]} features; D1-D5 only.", flush=True)
    results = lodo_eval(X, y, groups, jobs=args.jobs)
    save_results(*results, input_paths=paths, runtime_seconds=time.perf_counter() - started, jobs=args.jobs)


if __name__ == "__main__":
    main()
