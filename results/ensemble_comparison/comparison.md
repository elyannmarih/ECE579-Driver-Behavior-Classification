# Ensemble comparison on D1-D5

Both models use 30 randomly sampled configurations per outer fold, seed 42, the same five-second windows and 45 feature definitions, and nested leave-one-driver-out validation. Selection maximizes unweighted mean inner macro-F1. Each model has 600 inner fits and five outer refits. The parameter spaces remain specific to each algorithm; equal candidate counts do not imply equal runtime.

| Model | Accuracy (mean +/- sample SD) | Macro-F1 (mean +/- sample SD) |
| --- | --- | --- |
| Random Forest | 0.5423 +/- 0.0971 | 0.5171 +/- 0.1041 |
| Gradient Boosting | 0.5266 +/- 0.0826 | 0.4915 +/- 0.0987 |

## By driver

| Driver | RF macro-F1 | GB macro-F1 | GB minus RF |
| --- | --- | --- | --- |
| D1 | 0.3995 | 0.3764 | -0.0231 |
| D2 | 0.6582 | 0.6252 | -0.0329 |
| D3 | 0.4672 | 0.4892 | +0.0220 |
| D4 | 0.5885 | 0.5452 | -0.0433 |
| D5 | 0.4719 | 0.4214 | -0.0505 |

## Reproduction

`python -B src/gradient_boosting_random_search.py --jobs 6`

`python -B tests/verify_random_forest_results.py`

`python -B tests/verify_gradient_boosting_random_search.py`

`python -B src/compare_ensemble_searches.py`

The search runner requires an empty output directory. For a separate reproduction use `--output-dir results/gradient_boosting_random_search_reproduction`.

## Evaluation scope

This experiment uses only D1-D5. The corresponding final comparison on D6 is saved separately in `results/final_test_random_search/`, using 30-candidate GB selection on D1-D5 and the unchanged RF model. D6 was previously evaluated with six-setting GB; the original results remain archived in `results/final_test/`. The window study in `results/gradient_boosting_random_search/window_sensitivity/` also uses 30 GB candidates. The concrete error example in `results/gradient_boosting_random_search/error_analysis/` uses saved held-out D5 predictions from the same 30-candidate GB procedure.
