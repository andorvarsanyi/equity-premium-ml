# Reproducibility report

Expected outputs of the forecast runs (`python -m src.run_forecasts --set classic|extended`, plus `--window 30` for the rolling check) followed by `python -m src.analysis` (Python 3.13, package versions in `requirements.txt`, random seed 42).

| Item | Expected value |
|---|---|
| Raw file | `data/raw/PredictorData2023.xlsx`, SHA-256 `e7bf76e7c3b56566b1c6aec75264b7efbd0b68bd642cd2758c495afb7f20becb` |
| Modeling panel | 1,164 rows (1927-01 to 2023-12), 3 + 22 columns |
| Out-of-sample forecasts | 804 months per model (1957-01 to 2023-12); hyper-parameters chosen every January (67 times); HA, OLS, COMB, ridge, lasso, elastic net, PCR and PLS re-fitted monthly; RF, XGBoost and NN re-fitted annually; 103 NBER-recession months |
| Rolling-window runs | `results/classic_roll30/`, `results/extended_roll30/` (30-year window: 20 years training, 10 years validation) |
| Figures / tables | 25 PNG files in `figures/`, CSV tables in `results/tables/` |
| Tests | `python -m pytest -q` : 19 passed |

## Headline numbers (classic | extended predictor set)
| Model | R2_OS % | Clark-West p | HAC p | Holm p | CER gain pp | CER gain net 50bp | Break-even bp | CER-gain p (bootstrap) |
|---|---|---|---|---|---|---|---|---|
| Forecast combination | 0.58 \| 0.56 | 0.006 \| 0.003 | 0.010 \| 0.005 | 0.069 \| 0.028 | 0.74 \| 0.68 | 0.58 \| 0.52 | >200 \| >200 | 0.16 \| 0.10 |
| Ridge | -0.42 \| -1.53 | 0.397 \| 0.215 | 0.385 \| 0.201 | 1.000 \| 1.000 | 0.06 \| 0.11 | -0.45 \| -0.73 | 5.6 \| 6.7 | 0.95 \| 0.91 |
| Lasso | -1.13 \| -2.36 | 0.833 \| 0.732 | 0.856 \| 0.724 | 1.000 \| 1.000 | -0.58 \| -0.72 | -0.75 \| -1.23 | none \| none | 0.07 \| 0.16 |
| Elastic net | -1.20 \| -2.46 | 0.854 \| 0.728 | 0.881 \| 0.720 | 1.000 \| 1.000 | -0.74 \| -0.98 | -0.91 \| -1.52 | none \| none | 0.02 \| 0.06 |
| Principal components | -0.79 \| -0.67 | 0.035 \| 0.124 | 0.045 \| 0.149 | 0.348 \| 0.992 | -0.64 \| -0.99 | -0.95 \| -1.72 | none \| none | 0.74 \| 0.53 |
| Partial least squares | -3.71 \| -3.77 | 0.594 \| 0.368 | 0.597 \| 0.371 | 1.000 \| 1.000 | -0.57 \| -1.34 | -1.78 \| -2.81 | none \| none | 0.74 \| 0.47 |
| Random forest | -0.78 \| -1.61 | 0.181 \| 0.578 | 0.170 \| 0.579 | 1.000 \| 1.000 | -0.34 \| -0.33 | -0.94 \| -1.03 | none \| none | 0.74 \| 0.74 |
| Gradient boosting (XGBoost) | -4.03 \| -3.18 | 0.931 \| 0.935 | 0.855 \| 0.898 | 1.000 \| 1.000 | 0.12 \| 0.21 | -0.15 \| -0.22 | 22.9 \| 24.4 | 0.85 \| 0.71 |
| Neural network | -8.94 \| 0.62 | 0.889 \| 0.042 | 0.854 \| 0.062 | 1.000 \| 0.421 | -1.69 \| 1.81 | -2.78 \| 0.55 | none \| 71.7 | 0.12 \| 0.18 |
| ML ensemble | -2.86 \| -0.81 | 0.895 \| 0.560 | 0.862 \| 0.559 | 1.000 \| 1.000 | -0.27 \| 0.87 | -1.12 \| 0.17 | none \| 62.2 | 0.80 \| 0.36 |
| OLS kitchen sink | -8.75 \| -12.99 | 0.523 \| 0.054 | 0.525 \| 0.058 | 1.000 \| 0.485 | -0.69 \| 0.88 | -2.54 \| -0.77 | none \| 26.7 | 0.70 \| 0.65 |

Notes
* The historical average, OLS, combination, ridge, lasso, elastic net, PCR and PLS are deterministic and should match to two decimals.
* Random forest, XGBoost and the neural network use seed 42 but can differ in the last digits across platforms and library versions. The neural network in particular is sensitive to such differences: its 22-predictor R2_OS of +0.62% sits close to zero and depends on design choices (see the paper's discussion).
* The bootstrap p-values use a fixed seed.
* `tests/test_pipeline.py::test_headline_results_match_report` checks the deterministic numbers and the sign of the ML results on the saved forecasts; `test_no_lookahead_in_linear_forecasts` changes returns after 2010 and checks that earlier forecasts do not move.
