# Training and held-out diagnostics

Training scores are resubstitution scores on the fitted training rows; held-out scores use excluded drivers. Positive gaps are consistent with overfitting and/or cross-driver distribution shift, not proof that either alone caused the errors. Small gaps do not prove absence of overfitting or establish underfitting. No hyperparameters were retuned. D6 had already been inspected; these are descriptive supplementary diagnostics, not a fresh holdout test.

| Model | Training macro-F1 | Held-out macro-F1 | Gap |
| --- | --- | --- | --- |
| Random Forest | 0.9125 | 0.5171 | 0.3954 |
| Gradient Boosting | 0.8515 | 0.4915 | 0.3600 |
| Logistic Regression | 0.5682 | 0.4506 | 0.1176 |

All means are unweighted across the five development folds. Training predictions are evaluated on the same four drivers used to fit that fold. Original held-out scores were reproduced exactly; Logistic Regression was verified against its saved confusion matrices because the original run did not save per-window predictions.

Frozen final ensemble scores on D1-D5 and D6 are in train_test_scores.csv. A separate supplementary Logistic Regression final evaluation, if available, is not automatically mixed into this original-ensemble checkpoint comparison.
