# Window-size comparison: 30 candidates per ensemble

Nested driver validation on D1-D5; five-second results are reused unchanged. D6 is excluded and final models retain five-second windows.

| Model | Window | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) |
|---|---:|---:|---:|
| Random Forest | 2 s | 0.4963 ± 0.0607 | 0.4776 ± 0.0647 |
| Random Forest | 5 s | 0.5423 ± 0.0971 | 0.5171 ± 0.1041 |
| Random Forest | 7 s | 0.5316 ± 0.1292 | 0.5127 ± 0.1282 |
| Gradient Boosting | 2 s | 0.4845 ± 0.0535 | 0.4455 ± 0.0721 |
| Gradient Boosting | 5 s | 0.5266 ± 0.0826 | 0.4915 ± 0.0987 |
| Gradient Boosting | 7 s | 0.5436 ± 0.0899 | 0.5157 ± 0.0994 |

SD is sample standard deviation across five drivers, not a confidence interval. Model selection is repeated inside each outer training fold for each window length.
