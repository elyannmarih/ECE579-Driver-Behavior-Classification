# Final D6 comparison verification

Both ensembles use 30-candidate hyperparameter selection on D1-D5. GB selected candidate 0: 288 stages, learning rate 0.030710573677773714, depth 5, log2 features, minimum leaf size 3, minimum split size 9 and subsample 0.7. The selected configuration was fitted on all 5,316 development windows and saved before D6 prediction. Seed 42 and five-second features are retained. The training process blocks D6 access.

D6 had previously been evaluated with the six-setting GB method. The new search was adopted to match the configuration count of the primary ensemble comparison; selection used D1-D5 only. The new D6 scores were not used for parameter changes. These results therefore describe reevaluation of a previously inspected driver.

Independent verification reconstructed all 30 candidate means from 150 driver-validation scores, checked selection and source/input/model hashes, confirmed freeze-before-evaluation ordering, reconstructed all metrics and both confusion matrices, and replayed all 895 GB predictions without fitting. RF predictions are identical to the archive. Original D6 preprocessing verification still passes: 895 windows match the recordings, with no exact complete-window overlap with D1-D5.

RF accuracy is 0.5597765363128492 and macro-F1 is 0.5486852136314502 (501 correct). GB accuracy is 0.5865921787709497 and macro-F1 is 0.5766068589798571 (525 correct). GB leads these aggregate metrics on D6; RF retains higher DROWSY and AGGRESSIVE recall. One test driver does not provide across-driver standard deviation or establish general superiority.

The archived six-setting run and the supplementary GB window/error studies remain unchanged. Current D6 outputs are in this directory; the original run is in results/final_test/.
