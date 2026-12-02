# Final D6 test verification

Both models were selected and fitted using only D1–D5, then saved before D6 was inspected. The frozen manifest records input/source/model hashes, parameters, package versions and timestamps. RF used 30 candidates with five development validation folds; GB used six configurations with the same five folds. The final models were refitted on all 5,316 development windows. No parameter choices were changed after opening D6.

Three synthetic workflow tests passed: training cannot load the test set through the test loader, evaluation predicts once per model without fitting, and changed model files are rejected before test access. Independent checks reconstructed all 150 RF and 30 GB development validation scores and the selected configurations.

D6 contains 895 windows from five original sessions: 358 NORMAL, 356 DROWSY and 181 AGGRESSIVE. All 895 processed windows and labels exactly match the original sensor recordings after session-local, nonoverlapping 50-sample segmentation; 125 trailing samples are discarded across the five sessions. No complete sensor window is duplicated between D1–D5 and D6, or within D6.

One source-recording timestamp step moves backward by 9.73 seconds inside DROWSY test window 414 (zero-based). The prespecified sample-count segmentation was retained, without reordering or removing samples. Timestamps are not model features. This is a recording-quality limitation: the nominal five-second interpretation does not apply uniformly to that window. It is documented in `preprocessing_verification.json`.

The 895 predictions per model independently reproduce every reported metric, all six per-class rows and both confusion matrices. RF correctly classifies 501 windows (accuracy 0.559777, macro-F1 0.548685); GB correctly classifies 515 (accuracy 0.575419, macro-F1 0.566729). GB is better on these two aggregate metrics for this driver, while RF has higher DROWSY and AGGRESSIVE recall. This single-driver result does not establish superiority across unseen drivers; no across-driver standard deviation is reported for D6.

The 53 pre-existing development result files were unchanged by the final-test workflow. Verification scripts only read data/results and never adjust models or overwrite predictions.
