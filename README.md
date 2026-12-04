# ECE 579 — Driver Behavior Classification

Technical reproduction instructions for the majority-class baseline, acceleration-threshold baseline, Logistic Regression, Random Forest, Gradient Boosting, window-size sensitivity experiments, and D5 error analysis. Development workflows use D1–D5 only. The separate final-test workflow below evaluates frozen RF and GB models on D6.

## Supplementary evaluations

These post-presentation diagnostics supplement the primary five-second results; they do not replace the original searches, tune on D6, or change the reported ensemble predictions. D6 had already been inspected. The report includes the additions; the delivered presentation is unchanged.

### ROC, precision–recall, and conditional uncertainty

```text
python -B tests/test_supplementary_evaluation.py
python -B src/supplementary_evaluation.py all
python -B tests/verify_supplementary_evaluation.py
```

The recovery phase refits only the ten saved outer-fold ensemble configurations, using their original seed and feature order. It verifies every hard prediction against the primary results. D6 probabilities come from the hashed frozen ensemble checkpoints, without refitting. Original recordings are required to verify session boundaries against every processed sample string. Dataset discovery follows the sibling-directory/`--uah-root` convention below. Existing probability artifacts are protected; use `analyze` to regenerate only metrics/figures or a fresh `--output-dir` for a new recovery.

Outputs in `results/supplementary_evaluation/` include anonymized per-window class probabilities, per-driver/per-class ROC-AUC and average precision (AP), curve coordinates, six ROC/PR figures, and the D1–D5 graph with conditional 95% intervals. ROC uses one-vs-rest labels. AP is the non-interpolated precision–recall summary, not trapezoidal PR area. Macro scores average three classes within each driver, then give the five development drivers equal weight; probabilities from different outer models are not pooled into one ranking.

The intervals use 5,000 paired circular-block resamples within each recorded trip, preserving each trip length and class mix. The primary block is six five-second windows (30 nominal seconds); three and twelve windows (15/60 seconds) provide sensitivity checks. Blocks wrap only within their own trip. The 30-second choice is a pre-analysis heuristic, not an estimated dependence horizon. These exploratory percentile intervals are conditional on fixed models, recorded trips and short-range/local-stationarity assumptions. They exclude training, between-trip and new-driver uncertainty; they do not establish statistical superiority or correct session-label errors. D6 nominal durations inherit its documented timestamp anomaly. See `analysis_protocol.json` for the complete interpretation.

Metric definitions: [multiclass ROC](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html), [precision–recall](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html), and [time-series bootstrap](https://bashtage.github.io/arch/doc/bootstrap/timeseries-bootstraps.html).

### Logistic Regression on D6

```text
python -B tests/test_logistic_regression_final_test.py
python -B src/logistic_regression_final_test.py train
python -B src/logistic_regression_final_test.py evaluate
python -B src/logistic_regression_final_test.py verify
```

The original six configurations undergo five-fold driver validation using D1–D5 only. StandardScaler is fitted inside each training fold. Selection chooses C=0.1 with balanced class weights; the pipeline is refitted on all five drivers and frozen before the separate D6 evaluation. Outputs are in `results/logistic_regression_final_test/`; the local checkpoint remains under ignored `data/`. D6 accuracy is 0.4793 and macro-F1 is 0.4742. Both ensembles retain higher D6 macro-F1. Existing runs are protected; fresh output/model directories are required to repeat selection. This supplementary baseline result is not a new untouched holdout experiment.

### Training versus held-out performance

```text
python -B tests/test_train_test_diagnostics.py
python -B src/train_test_diagnostics.py
```

The diagnostics reuse selected configurations for Random Forest, Gradient Boosting and Logistic Regression, reproduce their held-out development scores, and record training resubstitution scores for the same fitted models. Final-model diagnostics use the frozen ensemble checkpoints and existing D6 predictions; the supplementary Logistic Regression final training/test scores remain in its separate summary. Outputs are in `results/train_test_diagnostics/`. A positive training-minus-test gap measures a generalization gap; it does not separate overfitting from changes in drivers, vehicles or roads. Training scores are descriptive and are not new model-selection criteria.

## Environment

Run commands from the repository root. The recorded experiments used Python **3.13.2**. Create an environment and install the existing pins:

```text
python -m venv .venv
```

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```sh
source .venv/bin/activate
```

```text
python -m pip install -r requirements.txt
```

`requirements.txt` pins NumPy 2.2.4, pandas 3.0.2, scikit-learn 1.8.0, Matplotlib 3.10.6, and SciPy 1.16.2 (used directly by Random Forest's parameter sampler). These are direct dependency pins, not a complete lockfile for all transitive dependencies. Saved Python and package versions are recorded in model `summary.json` files. No GPU requirement is recorded.

## Dataset source and restrictions

Obtain UAH-DriveSet from the [official dataset page](https://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/), linked by the authors' [reader repository](https://github.com/Eromera/uah_driveset_reader). The dataset's own `LICENSE` governs the recordings; the reader software's license is separate.

The inspected dataset license permits noncommercial research and teaching, requires attribution, and prohibits redistributing the dataset or modified copies. Only abstract derivatives that do not permit reconstruction may be distributed. Keep recordings, processed sample arrays, and source timestamps local. `data/` is ignored by Git. The archived error-analysis directory also ignores its timestamp-bearing prediction CSV, local example JSON, and runtime failure log. Do not force-add those files. Current error-analysis outputs omit exact timestamps and sample traces.

Dataset citation: E. Romera, L. M. Bergasa, and R. Arroyo, “Need data for driver behaviour analysis? Presenting the public UAH-DriveSet,” IEEE ITSC, 2016, pp. 387–392, [doi:10.1109/ITSC.2016.7795584](https://doi.org/10.1109/ITSC.2016.7795584).

## Local input layout

The five-second workflows require these existing processed files:

```text
data/
  train/
    D1traindata50.csv
    D2traindata50.csv
    D3traindata50.csv
    D4traindata50.csv
    D5traindata50.csv
```

Each CSV needs `data` and `label` columns. Each `data` cell is a Python-literal list of 50 strings, each containing nine whitespace-separated numbers. Labels are `NORMAL`, `DROWSY`, or `AGGRESSIVE`. Expected window counts are D1=965, D2=1,064, D3=1,089, D4=1,138, D5=1,060; total=5,316. The Average/Magnitude representations are not additional observations and are not loaded by Gradient Boosting.

Generate these inputs directly from the original recordings; existing processed CSVs are not required:

```text
python -B src/prepare_inputs.py --uah-root "../UAH-DRIVESET-v1"
python -B tests/verify_prepared_inputs.py
```

Repeat `--uah-root` for split copies, or set `UAH_DRIVESET_ROOT`. The default command processes only the exact 35 D1–D5 sessions and never enters D6 directories. It sorts sessions chronologically, retains the nine sensor columns and their source numeric tokens, maps NORMAL1/NORMAL2 to NORMAL, cuts non-overlapping 50-sample blocks within each session, and discards incomplete tails. No scaler, imputer, or other cross-window transformation is fitted. It writes `data/train/` and a local preprocessing manifest. Existing input files are never overwritten; use `--output-dir` to generate an independent copy.

The reconstruction was verified against all archived input hashes: 5,316 development windows and, separately after model freezing, 895 final-test windows. All six CSVs match byte-for-byte, including the existing D6 clock reversal; timestamps are excluded from the model inputs. The verifier uses archived hashes, so it works without a second copy of the processed data. Rebuilding both splits took approximately 10 seconds on the recorded Intel Core i7-13700H CPU. Run `python -B tests/test_delivery_reproduction.py` for session boundaries, input validation, D6 exclusion, checkpoint gating, overwrite protection, and training-only baseline selection checks.

For sensitivity and error reproduction, keep original recordings outside the repository:

```text
UAH-DRIVESET-v1/
  LICENSE
  README
  D1/<original-session-name>/RAW_ACCELEROMETERS.txt
  D2/<original-session-name>/RAW_ACCELEROMETERS.txt
  D3/<original-session-name>/RAW_ACCELEROMETERS.txt
  D4/<original-session-name>/RAW_ACCELEROMETERS.txt
  D5/<original-session-name>/RAW_ACCELEROMETERS.txt
```

There are seven required sessions per driver, 35 total; their exact identifiers are in `src/window_sensitivity.py::EXPECTED_SESSIONS`. Preserve session names. Use `--uah-root` to supply the directory containing D1–D5; repeated arguments support split dataset copies, provided each required accelerometer file occurs once. Alternatively set `UAH_DRIVESET_ROOT`. With no explicit argument, the existing scripts also discover sibling directories whose names contain `UAH-DRIVESET`. D6 files are neither required nor loaded.

The sensitivity preprocessing creates these local files for each `N` in 2, 5, 7:

```text
data/window_sensitivity/windows_Ns.npz
data/window_sensitivity/windows_Ns_metadata.csv
data/window_sensitivity/session_counts_Ns.csv
```

The D5 error reproducer requires the five-second NPZ and metadata as well as the processed training CSVs and original recordings.

## Existing five-second baselines

```text
python -B src/majority_baseline.py
python -B src/acceleration_threshold_baseline.py
```

Both commands print results and leave existing result files unchanged. They resolve `data/train/` relative to the working directory, so run them from the repository root. Both evaluate each driver against the other four training drivers.

The majority baseline selects the training majority label. The threshold baseline selects a threshold from 0.020 to 0.150 g in 0.001 g increments using training-driver macro-F1 on peak absolute filtered longitudinal acceleration. It predicts only NORMAL or AGGRESSIVE; it is not a multiclass linear statistical-feature model. Existing reference outputs are recorded in `results/gradient_boosting/baseline_comparison.txt`.

## Random Forest

```text
python -B src/random_forest.py --jobs 6
python -B tests/test_random_forest.py
python -B tests/verify_random_forest_results.py
```

The first command regenerates `results/random_forest/{lodo_folds.csv,hyperparameter_selection.csv,hyperparameter_inner_scores.csv,confusion_matrix.csv,predictions.csv,summary.json,report.txt}`. Five outer folds each exclude one driver before tuning. Within each fold, `RandomizedSearchCV` uses leave-one-driver-out on the remaining four drivers, selects highest mean inner macro-F1, refits on those four, and predicts the excluded driver. The 30 sampled configurations, random state 42, and original feature order are preserved. This requires 600 inner fits plus five refits. Search workers default to four; `--jobs` accepts 1–6, and each forest uses one worker.

Original inclusive search ranges are trees 100–499, maximum depth 3–14, minimum split size 2–9, minimum leaf size 1–4, maximum features `sqrt`/`log2`/0.5, and class weight `None`/`balanced`. Every outer fold uses the same 30 candidates; ties select the first sampled candidate. The primary comparison uses 30 configurations per ensemble; both use driver-separated inner selection and outer evaluation.

The 45 features retain their original stats-major order: nine channel means, nine population standard deviations (`ddof=0`), minima, maxima, and absolute peaks. No cross-window preprocessing is fitted. Output class order is NORMAL, DROWSY, AGGRESSIVE, matching GB. Summaries use unweighted means and sample SD (`ddof=1`) across drivers. Saved predictions contain only driver, zero-based processed-file row, true class, and predicted class; no signals or source timestamps. `summary.json` records versions, runtime, input hashes, selected parameters, and a CRLF-to-LF-normalized source hash.

The historical `results/random_forest_result.txt` is preserved, but its non-nested development scores are superseded for the final model comparison by the new nested results. D6 is not read. The test command checks actual small-model search isolation, retained features/candidates, selection and metric reconstruction, and import safety without loading project data.

The saved-result verifier is read-only. It independently rebuilds metrics and the confusion matrix from every prediction, matches true labels and row order against the five development CSVs, checks all 600 inner scores and 150 candidate records, and verifies input/source hashes. Run it after generating the nested results.

The archived charts from `python -B src/random_forest_figures.py` use the earlier GB results and write `results/random_forest/figures/{model-comparison.png,by-driver.png}`. Current presentation comparisons instead use `python -B src/compare_ensemble_searches.py`, described below, with both ensembles' 30-candidate results. Baseline means/SDs remain sourced from `results/gradient_boosting/baseline_comparison.txt`.

## Archived Gradient Boosting: six-setting analyses

```text
python -B src/gradient_boosting.py
```

This regenerates `results/gradient_boosting/{lodo_folds.csv,hyperparameter_selection.csv,hyperparameter_inner_scores.csv,confusion_matrix.csv,summary.json,report.txt}`. It performs five outer leave-one-driver-out folds. Within each outer fold, the four training drivers alone determine the parameters through inner leave-one-driver-out validation.

Features are mean, population standard deviation (`ddof=0`), minimum, maximum, and peak absolute value for each of nine channels: 45 values per window. There is no feature scaling in this implementation. The existing search uses 100/200/300 estimators and learning rates 0.05/0.10; maximum depth=3 and random state=42. Selection maximizes mean inner macro-F1, breaking ties by fewer estimators then lower learning rate. Headline scores are unweighted means across the five held-out drivers, with sample SD (`ddof=1`).

Full reproduction commands overwrite their documented outputs. Use a separate working copy when preserving the saved artifacts byte-for-byte is necessary. The lightweight checks and figure-copy workflow below preserve them.

## Ensemble comparison with 30 configurations per model

```text
python -B tests/test_gradient_boosting_random_search.py
python -B src/gradient_boosting_random_search.py --jobs 6
python -B tests/verify_random_forest_results.py
python -B tests/verify_gradient_boosting_random_search.py
python -B src/compare_ensemble_searches.py
```

This D1–D5 experiment compares the verified RF search with a 30-candidate randomized GB search. Both use the same 5,316 five-second windows, the same 45 statistical features (retaining each implementation's feature order), five outer driver folds, four inner driver folds, mean inner macro-F1 selection, seed 42, and first-sampled-candidate tie breaking. Each model evaluates 600 inner fits and five outer refits. The RF results are reused only after verifying the source, input hashes, candidate count, predictions, and selection records. No additional RF training is needed to compare the unchanged protocol.

GB samples these model-specific ranges: 100–499 boosting stages; a log-uniform learning rate from 0.01 to 0.20; depth 1–5; minimum split size 2–9; minimum leaf size 1–4; maximum features `None`/`sqrt`/`log2`/0.5; and subsample 0.70/0.85/1.00. Its default log-loss objective and seed 42 are retained, with no early stopping or feature scaling. GB depth varies over shallow trees appropriate to additive boosting; RF retains its original depth range. Equal candidate counts match the number of configurations evaluated, not compute time or identical parameter spaces. The complete candidate list, ranges, software versions, and source hashes are saved in `search_manifest.json` before any fit, with no changes based on the resulting scores.

The runner writes only `results/gradient_boosting_random_search/` and refuses to overwrite an existing run. Use `--output-dir results/gradient_boosting_random_search_reproduction` for another run. Its dataset access guard permits only the five exact D1–D5 CSVs. Feature equivalence to RF is checked with `rtol=atol=1e-12`, allowing only floating-point reduction-order differences. Per-driver checkpoints, all 600 inner scores, all 150 candidate records, and all 5,316 outer predictions are saved. The independent verifier reconstructs every metric, checks candidate selection, confirms identical test rows to RF, and validates the hashes.

The comparison command produces `results/ensemble_comparison/{model_comparison.csv,by_driver.csv,model_comparison.png,by_driver.png,comparison.md}` and the five-model slide chart `baseline_comparison.png` with its source table `baseline_comparison.csv`. Means are unweighted across drivers; error bars are sample SD, not confidence intervals. This development experiment does not read D6. The final-test workflow below evaluates the 30-candidate GB procedure on D6. The current window study also uses 30 configurations per ensemble. The concrete GB error example uses the saved D5 predictions from this same 30-candidate procedure.

## Window-size comparison: 30 configurations per ensemble

```text
python -B tests/test_gradient_boosting_window_sensitivity.py
python -B -u src/gradient_boosting_window_sensitivity.py --jobs 6
python -B tests/verify_gradient_boosting_window_sensitivity.py
python -B src/compare_window_searches.py
```

The current study uses the same fixed 30 GB candidates, seed 42, 45 feature definitions, nested driver folds and macro-F1 selection as the primary five-second comparison. For both RF and GB, parameter selection is repeated inside each outer training fold at each duration. It compares 20-, 50- and 70-sample windows from the same 35 D1–D5 sessions, with incomplete session tails discarded. The resulting counts are 13,308, 5,316 and 3,791 windows. GB's verified five-second results are copied byte-for-byte; only seven- and two-second GB models are newly fitted, requiring 1,200 inner fits and ten refits. RF's verified window results are reused unchanged.

The GB runner blocks D6 inputs, final-model checkpoints and final-test artifacts. It confirms exact five-second reconstruction, identical raw recordings to the RF window study, equal features after column reordering, and identical test rows and labels at every duration. This is a development sensitivity study: five seconds remains the final-model window, and no D6 result or model is changed.

Outputs are under `results/gradient_boosting_random_search/window_sensitivity/`, including the fixed candidate protocol, source/input hashes, per-driver checkpoints, all selection scores and predictions, comparison tables and paired differences. Existing output is protected; `--resume` preserves complete window lengths after checking the unchanged protocol and reference. An interrupted partial window is recomputed. Use `--output-dir` for a separate run; the verifier targets the default delivered directory. Dataset discovery follows the existing sibling-directory convention or `UAH_DRIVESET_ROOT`; repeated `--uah-root` arguments are supported.

The independent verifier reconstructs all 22,415 predictions, 1,800 inner scores and 450 candidate records across the three durations, verifies five-second file identity, and compares window counts and test rows with RF. `compare_window_searches.py` requires verified results and writes the six-row comparison table, mean/SD chart and per-driver chart under `results/ensemble_comparison/window_sensitivity/`. Original six-setting GB sensitivity outputs remain archived in their original folder.

Verified macro-F1 results (unweighted mean ± sample SD across five drivers):

| Window | Random Forest | Gradient Boosting |
|---|---:|---:|
| 2 seconds | 0.4776 ± 0.0647 | 0.4455 ± 0.0721 |
| 5 seconds | 0.5171 ± 0.1041 | 0.4915 ± 0.0987 |
| 7 seconds | 0.5127 ± 0.1282 | 0.5157 ± 0.0994 |

RF's highest mean occurred at five seconds; GB's occurred at seven seconds. Relative to five seconds, two seconds improved D1 slightly for GB and reduced D2–D5; seven seconds improved all five GB scores. RF improved D2–D5 at seven seconds but declined on D1. Window length changes both temporal aggregation and the number of training examples, so these descriptive results do not establish a universally optimal duration. The two new GB runs completed 1,210 fits in 79.26 evaluation wall-clock minutes with six workers. Independent verification passed, and all 34 protected final-result/model files remained unchanged. The final five-second models and D6 results are unchanged.

## Archived window-size sensitivity: six-setting GB

Replace the example root with the actual local dataset directory:

```text
python -B src/window_sensitivity.py --uah-root "../UAH-DRIVESET-v1"
```

For split copies:

```text
python -B src/window_sensitivity.py --uah-root "../UAH-DRIVESET-part1" --uah-root "../UAH-DRIVESET-part2"
```

The single command runs all three lengths, in order **5, 7, 2 seconds**. There is no per-length CLI switch. Windows contain 50, 70, or 20 samples respectively, never cross session boundaries, and discard incomplete session tails. The script reuses the original 45-feature extractor and nested Gradient Boosting selection. It checks five-second reconstruction and the original five-second model metrics before proceeding to the other lengths. Outputs and five figures are under `results/gradient_boosting/window_sensitivity/`.

To rebuild local arrays and verify five-second reconstruction without fitting models:

```text
python -B src/window_sensitivity.py --uah-root "../UAH-DRIVESET-v1" --verify-only
```

This command writes local processed arrays **and overwrites** `results/gradient_boosting/window_sensitivity/verification.json`. For a read-only verification of the existing setup, use the tests below instead.

## Current D5 error analysis: 30-candidate Gradient Boosting

```text
python -B src/gradient_boosting_error_analysis.py
python -B tests/verify_gradient_boosting_error_analysis.py
```

This analysis uses the verified five-second predictions from `results/gradient_boosting_random_search/`, without fitting another model or accessing D6. It reconstructs D1–D5 windows and features, then selects the first DROWSY-to-AGGRESSIVE error in D5 CSV order. Correctly predicted DROWSY and AGGRESSIVE comparators are the closest examples on the same road type in all 45 features, divided by population standard deviations from D1–D4. Scaling is for descriptive comparison only.

The selected error is row 342; the correct comparators are rows 444 and 288 (zero-based). Their filtered lateral means are −0.41016, −0.27762 and −0.03434 g. Four of the 4,256 D1–D4 training windows have an equally negative lateral mean; all four are labeled AGGRESSIVE. This is a feature/label association, not a causal explanation of the model. DROWSY is a session label rather than a measurement of momentary sleepiness.

The held-out D5 model was selected from 30 candidates using only D1–D4: 354 stages, learning rate 0.08471354625326555, depth 1, all features, minimum leaf size 2, minimum split size 8, and subsample 0.85. Its 202 DROWSY-to-AGGRESSIVE errors and all 1,060 predictions match the saved primary run. Outputs under `results/gradient_boosting_random_search/error_analysis/` include selected examples, abstract features, prediction references, verification, a six-feature report figure, and a single-feature slide figure. Independent verification checks all three examples, 135 feature values, comparator selection, training counts, parameter provenance and reference hashes. Original recordings, sample traces and exact timestamps are not exported.

## Archived D5 misclassification reproduction: six-setting GB

```text
python -B results/gradient_boosting/error_analysis/reproduce_d5_error.py --uah-root "../UAH-DRIVESET-v1"
```

The command verifies D1–D5 recordings and features, then reruns only the D5 outer fold: eight training-driver inner fits and one final fit. It checks the original D5 metrics, all 24 inner scores, and the confusion matrix. The selected window and comparisons follow the deterministic rule recorded in `selected_examples.json`. Outputs remain under `results/gradient_boosting/error_analysis/`; source timestamp endpoints are kept only in ignored local evidence. No per-sample sensor arrays or reconstructive signal plots are exported.

## Regenerate archived six-setting figures without training or raw data

```text
python -B src/reproduce_figures.py --verify
```

This wrapper calls the existing plotting functions using saved fold results, confusion matrices, and selected-example summary features. It writes copies to ignored `data/reproduced_figures/`, compares decoded pixels with the originals, and fails on a mismatch. It does not write under `results/` or load recordings. All six figures were regenerated with identical pixels in the recorded package environment:

```text
results/gradient_boosting/window_sensitivity/figures/macro_f1_by_window.png
results/gradient_boosting/window_sensitivity/figures/accuracy_by_window.png
results/gradient_boosting/window_sensitivity/figures/drowsy_f1_by_window.png
results/gradient_boosting/window_sensitivity/figures/per_driver_macro_f1.png
results/gradient_boosting/window_sensitivity/figures/confusion_matrices.png
results/gradient_boosting/error_analysis/feature_comparison.png
```

Fonts, rendering libraries, and platform differences can change pixels on another machine even with matching numerical results. No standalone figures are saved by the majority, threshold, or original five-second Gradient Boosting scripts.

## Recorded hardware and runtime

The sensitivity `summary.json` records **Windows 11, Intel Core i7-13700H, 20 logical CPUs**, Python 3.13.2, and the NumPy/pandas/scikit-learn versions listed above. Its recorded evaluation runtimes are:

| Window | Windows | Wall seconds | CPU seconds |
|---|---:|---:|---:|
| 2 s | 13,308 | 2,953.186 | 2,856.000 |
| 5 s | 5,316 | 1,212.991 | 1,170.891 |
| 7 s | 3,791 | 856.538 | 826.156 |
| Total | — | 5,022.715 | 4,853.047 |

These timers surround model evaluation after preprocessing/feature extraction; the total is their sum, not complete end-to-end process time. The original five-second Gradient Boosting `summary.json` reports 23 minutes, with no hardware record for that run. Baseline and D5 error-analysis runtimes were not saved. These are inspected historical records, not new timing measurements; no expensive experiment was rerun to populate this README.

## Validation and D6 exclusion

```text
python -B tests/verify_saved_results.py
python -B tests/verify_additional.py
python -B tests/test_window_sensitivity.py
python -B tests/test_logistic_regression.py
python -B src/reproduce_figures.py --verify
```

`verify_saved_results.py` reuses the existing saved-result checks without model fitting or D6 path probes. `verify_additional.py` reads D1–D5 CSVs and runs small synthetic staged-prediction checks. `test_window_sensitivity.py` verifies window boundaries, features, metrics, selection isolation, and exact reconstruction from 35 D1–D5 recordings; its D6 exclusion test uses an artificial temporary fixture, not reserved D6 data. It does not save rebuilt windows or rerun the nested experiment. Dataset roots for this test follow `UAH_DRIVESET_ROOT` or sibling discovery.

The older complete `tests/verify_gradient_boosting.py` entry point also probes whether a reserved D6 path exists and trains one real Gradient Boosting fold. It is intentionally not part of the strict no-D6-access, no-retraining command set above. Its source remains unchanged.

Random Forest, Gradient Boosting, Logistic Regression, sensitivity, error-analysis, and figure-wrapper paths derive from their script locations. Existing majority and threshold baseline scripts use repository-relative paths. No required command needs a personal absolute path. The unfinished SVM implementation is outside this reproduction workflow.

## Multiclass linear baseline

```text
python -B src/logistic_regression.py
python -B tests/test_logistic_regression.py
```

The linear baseline reuses `gradient_boosting.load_drivers`, `feature_names`, and `classification_scores`: the same D1–D5 five-second inputs, 45 statistical features, and metric definitions. Every inner and final outer fit creates a fresh `StandardScaler` → `LogisticRegression` pipeline. Scaling is fitted only on that fit's training drivers. Balanced class weights, when selected, are calculated by scikit-learn using only those training labels.

The approved search has exactly six configurations: `C=[0.1, 1.0, 10.0]` crossed with `class_weight=[None, 'balanced']`. All use L2 regularization, `solver='lbfgs'`, `max_iter=2000`, `tol=1e-4`, and the established random state 42. With the pinned scikit-learn 1.8.0, `l1_ratio=0.0` specifies L2 without the deprecated `penalty` argument, and `lbfgs` fits the multinomial loss for the three classes. See the [versioned LogisticRegression API](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html).

For each outer held-out driver, the remaining four drivers undergo inner leave-one-driver-out evaluation. Selection maximizes their unweighted mean macro-F1; the selected configuration is refitted on all four training drivers and evaluated once on the outer driver. The experiment requires 120 inner fits plus five final fits. A convergence warning aborts the run; an exactly tied best mean score also stops for an explicit decision instead of silently introducing a tie-breaking rule.

Outputs are separate from existing experiments:

```text
results/logistic_regression/lodo_folds.csv
results/logistic_regression/hyperparameter_inner_scores.csv
results/logistic_regression/hyperparameter_selection.csv
results/logistic_regression/driver_confusion.csv
results/logistic_regression/confusion_matrix.csv
results/logistic_regression/summary.json
```

The CSVs encode no class weighting as `none`; the JSON search grid uses `null`. The summary records selected parameters, per-driver scores, means and sample SDs, versions, input/source hashes, and measured wall/CPU runtime. Its runtime includes input loading and feature extraction through evaluation, excluding file saving; this differs from the sensitivity evaluation-only timers. Fit diagnostics verify scaler sample counts, means, and variances against the corresponding training rows. No original samples, source timestamps, fitted scaler vectors, or individual feature matrices are exported. Outputs retain the UAH-DriveSet citation.

Recorded outer-fold results from `results/logistic_regression/lodo_folds.csv`:

| Held-out driver | C | Class weight | Accuracy | Macro-F1 |
|---|---:|---|---:|---:|
| D1 | 0.1 | balanced | 0.357513 | 0.348721 |
| D2 | 1.0 | balanced | 0.537594 | 0.538279 |
| D3 | 0.1 | balanced | 0.494031 | 0.472275 |
| D4 | 1.0 | balanced | 0.449033 | 0.421254 |
| D5 | 0.1 | None | 0.532075 | 0.472670 |

Mean accuracy is 0.474049 with sample SD 0.074180; mean macro-F1 is 0.450640 with sample SD 0.070507. This run recorded 23.812 seconds wall time and 23.172 seconds CPU time. All 125 fits converged; the maximum iteration count was 328 and there were no exactly tied best configurations. Every fitted scaler's recorded mean/variance discrepancy from its training rows was zero. The eight linear-baseline tests check split isolation, scaling, convergence handling, exact-tie handling, and consistency of the saved selections and metrics.

## Final comparison on D6: 30 configurations per ensemble

Final GB selection uses the same 30 sampled candidates, seed 42, five-second features and macro-F1 metric as the primary development study. Five-fold leave-one-driver-out validation across D1–D5 selects the configuration, which is refitted on all 5,316 development windows and saved before evaluation on the 895 D6 windows. This adds 150 validation fits and one refit. RF retains its verified 30-candidate configuration and frozen model; the workflow checks that its D6 predictions are identical to the archived predictions.

```text
python -B src/final_test_random_search.py train --jobs 6
python -B src/final_test_random_search.py evaluate
python -B tests/verify_final_test_random_search.py
python -B src/final_test_figures.py --results-dir results/final_test_random_search
```

Run this after the archived workflow below has produced the verified RF checkpoint and D6 preprocessing. The new runner records the candidate list and selection rule before fitting and blocks D6 access during training. It writes selection scores, frozen provenance, predictions, confusion matrices, per-class metrics and the final summary to `results/final_test_random_search/`. Models remain local under ignored `data/final_models_random_search/`. Existing runs cannot be overwritten; use matching `--output-dir` and `--model-dir` arguments for a separate reproduction. The saved-result verifier targets the delivered default run and reconstructs all 150 validation scores and 895 test predictions, checks hashes, and replays inference without training.

D6 had previously been evaluated when GB used the six-setting search. To match the primary 30-candidate comparison, GB was selected again using D1–D5 only, frozen and reevaluated on D6. No parameters were adjusted from the new D6 result. This is a reevaluation of a previously inspected test driver, not a first-use untouched holdout. The archived six-setting results remain under `results/final_test/`; the current main comparison is under `results/final_test_random_search/`.

The selected GB configuration has 288 stages, learning rate 0.030710573677773714, depth 5, `max_features=log2`, minimum leaf size 3, minimum split size 9 and subsample 0.70. Selection plus refitting took 5.81 minutes with six workers. The independent verifier passed for all 150 validation scores and 895 predictions. Final D6 results are:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Random Forest | 0.5598 | 0.5487 |
| Gradient Boosting | 0.5866 | 0.5766 |

GB leads these aggregate scores on D6, while RF retains higher DROWSY and AGGRESSIVE recall. These are descriptive results for one test driver, with no across-driver SD.

## Archived D6 workflow: six-setting GB and unchanged RF

This archived comparison keeps five-second windows and each model's original feature order and search space. Final parameter selection uses leave-one-driver-out validation across D1–D5: each selection fit trains on four development drivers and validates on the fifth. RF uses 30 candidates and seed 42; reference GB uses six configurations. The selected models are fitted on all 5,316 development windows and frozen before the original D6 evaluation. These selection scores are development scores, separate from the test metrics.

The execution order is:

```text
python -B tests/test_final_test.py
python -B -u src/final_test.py train --jobs 6
python -B tests/verify_final_test_results.py --selection-only
python -B src/prepare_inputs.py --split final --uah-root "../UAH-DRIVESET-v1"
python -B tests/verify_d6_preprocessing.py
python -B -u src/final_test.py evaluate
python -B tests/verify_final_test_results.py
```

The preprocessing check finds sibling UAH-DriveSet directories or accepts repeated `--uah-root` arguments. It requires a frozen protocol before inspecting D6 and compares the processed CSV against consecutive 50-sample windows from the original sessions, including labels and discarded session tails. It never changes the data or models.

The training phase performs 151 RF fits and 11 GB fits (GB reuses staged predictions for its three estimator counts). It writes selection records and `results/final_test/frozen_protocol.json`, including parameter choices, input/source hashes, model hashes, versions and freeze time. Serialized models are local checkpoints under ignored `data/final_models/`. Only locally generated checkpoints matching the recorded hashes are loaded. The evaluation phase predicts D6 once with each model and saves `predictions.csv`, both confusion matrices, `per_class.csv`, `summary.json` and `report.txt` under `results/final_test/`. No tuning is performed on D6, and there is no across-driver SD for this single held-out driver.

Existing frozen experiments and started evaluations are not overwritten. For an independent reproduction, retain the archived experiment and use a separate experimental copy with an empty `results/final_test/` directory and the same pinned environment and input data. Checkpoints are not committed with the repository; the hash verifier requires the original local checkpoints or a complete reproduced experiment with its own manifest. `tests/verify_final_test_results.py` is read-only: it checks all development selection scores, selected parameters, source/input/model hashes, freeze-before-test ordering, every test label and prediction, manual metric reconstruction, and exact sensor-window overlap between development and test data.

The final preprocessing command creates `data/validation/D6validationdata50.csv` only after checking the frozen protocol and the hashes of both local model checkpoints. It does not unpickle models or make predictions. For an independent output directory, pass `--output-dir`; `--frozen-protocol` and `--model-dir` accept explicitly selected experiment locations. `python -B tests/verify_prepared_inputs.py --include-final` checks the archived six-file reconstruction after final inputs exist. In an independent rerun, retain a copy of the archived manifests if comparing against the original hashes.

An additional training-majority reference can be regenerated without model inference:

```text
python -B src/final_test_baseline.py
```

It selects NORMAL from the D1–D5 training counts (2,272 / 1,636 / 1,408), then scores that fixed class against archived D6 labels. Accuracy is 0.4000 and macro-F1 is 0.1905. Outputs are separate under `results/final_test_baseline/`; the original RF/GB results and frozen files remain unchanged. This reference was added after the original final test and is explicitly identified as an archived-label calculation.

## Random Forest window-size sensitivity on D1–D5

This additional development study evaluates 2-, 5-, and 7-second windows using the same 35 recordings, session boundaries, incomplete-tail policy, and labels as the Gradient Boosting sensitivity experiment. It was added after the final five-second evaluation; it does not change the final models or use D6 to choose a window size.

```text
python -B tests/test_random_forest_window_sensitivity.py
python -B -u src/random_forest_window_sensitivity.py --jobs 6
python -B tests/verify_random_forest_window_sensitivity.py
python -B src/compare_window_sensitivity_figures.py
```

Dataset discovery follows `UAH_DRIVESET_ROOT` or the sibling-directory convention used by `src/window_sensitivity.py`; the training command also accepts repeated `--uah-root` arguments. D6 directories, final-test input paths, and saved final-test artifacts are excluded. No processed arrays or original timestamps are exported.

RF retains its 45 statistics in the original feature order, seed 42, and 30-candidate search space. For each window length, nested leave-one-driver-out evaluation selects parameters using only the four outer training drivers, refits on those four, and evaluates the fifth. The new 2- and 7-second evaluations require 605 fits each. The five-second result is reused byte-for-byte after verifying the saved predictions and confirming exact reconstruction of all 5,316 reference windows; it is not presented as a new fit.

Outputs are separate under `results/random_forest/window_sensitivity/`: the fixed protocol and hashes, per-window selections and predictions, comparison table, per-driver and per-class metrics, paired differences from five seconds, verification results, and figures. Each completed window length is checkpointed. `--resume` requires unchanged source, inputs, search settings, and reference hashes; existing completed lengths are reused. Run the verifier after training to reconstruct all metrics and selected candidates, compare the window counts with GB, and retain only relevant environment fields from the shared hardware helper. The headline uncertainty is sample standard deviation across five drivers, not a confidence interval.

| Window | Windows | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) |
| --- | ---: | ---: | ---: |
| 2 seconds | 13,308 | 0.4963 ± 0.0607 | 0.4776 ± 0.0647 |
| 5 seconds (verified reference) | 5,316 | 0.5423 ± 0.0971 | 0.5171 ± 0.1041 |
| 7 seconds | 3,791 | 0.5316 ± 0.1292 | 0.5127 ± 0.1282 |

Five seconds produced RF's highest mean macro-F1. Relative to five seconds, two seconds improved D1 but reduced D2–D5; seven seconds improved D2–D5 but reduced D1. These descriptive results do not establish a universally optimal window length. The new runs completed 1,210 fits in 24.70 wall-clock minutes with six search workers. Independent verification reconstructed all 22,415 saved predictions, 1,800 inner validation scores, and 450 candidate-selection records across the three sizes, and confirmed the five-second reference remained byte-identical. D6 was not accessed.
