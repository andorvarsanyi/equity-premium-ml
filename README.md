# Can Machine Learning Predict the Equity Premium?

**An out-of-sample comparison of 11 forecasting models on 97 years of US stock market data (1927–2023)**

Andor Varsanyi · MSc Banking and Finance · ZHAW School of Management and Law

🌐 [See all my projects on my portfolio website](https://andorvarsanyi.github.io)

Python · scikit-learn · XGBoost · neural networks · econometrics · portfolio backtesting · pytest · LaTeX research paper

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green) ![Tests](https://img.shields.io/badge/tests-pytest-brightgreen) ![Paper](https://img.shields.io/badge/paper-PDF-red)

### Quick Access

* 📄 **Research paper:** [**Read the full PDF (`paper/paper.pdf`)**](paper/paper.pdf) *(53 pages, ZHAW thesis layout, IMRAD structure, appendix with all tables and figures)* · [LaTeX sources (`paper/`)](paper/)
* 🐍 **Python notebook:** [**Executed walk-through (`notebooks/equity_premium_ml.ipynb`)**](notebooks/equity_premium_ml.ipynb) *(code, comments, all charts)*
* 📦 **Source code:** [`src/`](src/) *(forecasting engine, models, evaluation, plotting)* · [`tests/`](tests/) *(19 automated checks, including a look-ahead test)*
* 📊 **Results:** [`results/`](results/) *(forecasts and tables as CSV)* · [`figures/`](figures/) *(25 charts)* · [Reproducibility report](results/reproducibility_report.md)
* 🗂 **Data:** [Data provenance and checksum](data/README.md)
* 🔁 **Reproduce:** [How to run everything](#how-to-reproduce)

---

### The question

Do machine-learning models forecast the monthly US stock market return (the equity premium) better than a simple historical average, without look-ahead, and does any statistical gain turn into money for an investor?

### The answer in five lines

1. **With the 14 classic predictors no ML model beats the historical average.** Out-of-sample R² ranges from −0.4% (ridge) to −8.9% (neural network).
2. **With 22 predictors one neural network does (+0.62%), but the result is fragile.** It does not survive a multiple-testing correction (Holm p = 0.42) and turns negative after 1990 and with a 30-year rolling window.
3. **The simplest model is the most reliable.** An equal-weighted average of one-variable forecasts is positive in both predictor sets (+0.58% / +0.56%).
4. **Overfitting explains most failures.** Flexible models fit the estimation window well and lose out of sample.
5. **The economic gains are not statistically significant, and after 50 bp costs no strategy beats buy-and-hold.**

![Out-of-sample R² by model](figures/fig06_r2oos_models.png)

---

## Research question

*Do machine-learning models forecast the monthly US equity premium better than the historical average out of sample, and does any statistical improvement translate into economic value for an investor?*

| Paper | Finding this project builds on |
|---|---|
| Welch & Goyal (2008), *Review of Financial Studies* | Popular return predictors fail out of sample |
| Goyal, Welch & Zafirov (2024), *Review of Financial Studies* | The failure persists for newer predictors (their sample ends in 2021; this project's data vintage runs to 2023) |
| Rapach, Strauss & Zhou (2010), *Review of Financial Studies* | Combining forecasts works better than any single model |
| Gu, Kelly & Xiu (2020), *Review of Financial Studies* | Machine learning improves return prediction for individual stocks |

## Key results

1. **The Welch–Goyal result still holds with data to 2023.** 14 of 22 predictors have a negative out-of-sample R². Five have a conventional in-sample t-statistic above 1.96, but only one (the T-bill rate) does with Newey–West HAC standard errors.
2. **With 14 predictors no ML model beats the historical average** (R²_OS from −0.4% for ridge to −8.9% for the neural network). **With 22 predictors the neural network does (+0.62%, Clark–West p = 0.04), but not robustly:** the Holm-adjusted p-value is 0.42, and R²_OS turns negative from 1990 (−0.19%) and with a 30-year rolling window (−2.6%). All other ML models stay negative. Supervised PLS does worse than PCR.
3. **Simple beats complex, but only just.** The forecast combination is the only approach that is positive in both predictor sets (+0.58% / +0.56%, p = 0.006 / 0.003). After Holm corrections its p-values are 0.03 to 0.20 depending on the correction, so the evidence is suggestive, and its advantage fades after 1990.
4. **Overfitting explains most failures.** The random forest explains 7.5% (10% with 22 predictors) of return variance in its estimation windows but loses out of sample. The lasso keeps no predictor at all in 36 of 67 years. With 14 predictors the network's losses come from the 36 years in which validation picks a weak penalty (89% of its loss).
5. **Economic gains are not significant.** The 22-predictor network adds 1.81 percentage points a year in certainty-equivalent return before and 0.55 after 50 bp costs (break-even 72 bp), with a −35% instead of −66% maximum drawdown. The combination adds 0.7 before and 0.5–0.6 after costs. None of the block-bootstrap tests rejects a zero gain.
6. **Buy-and-hold is hard to beat.** The historical-average benchmark strategy (leveraged to 150% in 47% of months) has CER 6.82%, against 7.79% for simply holding the S&P 500. Before costs only the 22-predictor network beats buy-and-hold (8.63%); after 50 bp costs (7.20%) no strategy does.

| | Classic predictors (14) | | | Extended predictors (22) | | |
|---|---:|---:|---:|---:|---:|---:|
| **Model** | **R²_OS (%)** | **ΔCER (pp/yr)** | **ΔCER net 50 bp** | **R²_OS (%)** | **ΔCER (pp/yr)** | **ΔCER net 50 bp** |
| **Forecast combination** | +0.58\*\*\* | +0.74 | +0.58 | +0.56\*\*\* | +0.68 | +0.52 |
| Neural network | −8.94 | −1.69 | −2.78 | +0.62\*\* | +1.81 | +0.55 |
| Ridge | −0.42 | +0.06 | −0.45 | −1.53 | +0.11 | −0.73 |
| Lasso | −1.13 | −0.58 | −0.75 | −2.36 | −0.72 | −1.23 |
| Elastic net | −1.20 | −0.74 | −0.91 | −2.46 | −0.98 | −1.52 |
| Principal components | −0.79\*\* | −0.64 | −0.95 | −0.67 | −0.99 | −1.72 |
| Partial least squares | −3.71 | −0.57 | −1.78 | −3.77 | −1.34 | −2.81 |
| Random forest | −0.78 | −0.34 | −0.94 | −1.61 | −0.33 | −1.03 |
| Gradient boosting (XGBoost) | −4.03 | +0.12 | −0.15 | −3.18 | +0.21 | −0.22 |
| ML ensemble | −2.86 | −0.27 | −1.12 | −0.81 | +0.87 | +0.17 |
| OLS kitchen sink | −8.75 | −0.69 | −2.54 | −12.99\* | +0.88 | −0.77 |

<sub>Out-of-sample period 1957–2023 (804 months). Stars: unadjusted one-sided Clark–West (2007) test, \* 10%, \*\* 5%, \*\*\* 1% (HAC and Holm-adjusted p-values are in the paper). ΔCER: certainty-equivalent return gain over the historical-average strategy for a mean-variance investor (γ = 3, equity weight 0–150%); net = after 50 bp transaction costs.</sub>

<table>
<tr>
<td><img src="figures/fig15_train_vs_test.png" alt="In-sample vs out-of-sample R²"></td>
<td><img src="figures/fig22_cost_sensitivity.png" alt="Net CER gain vs transaction costs"></td>
</tr>
<tr>
<td><img src="figures/fig18_wealth.png" alt="Wealth before and after costs"></td>
<td><img src="figures/fig07_cdsfe_models.png" alt="Cumulative performance vs historical average"></td>
</tr>
</table>

## Methodology

- **Data:** Goyal–Welch–Zafirov monthly predictor data (2023 vintage; provenance, column mapping and checksum in [`data/README.md`](data/README.md)). Target: S&P 500 total return minus the T-bill rate. 14 classic predictors plus 8 newer ones. A data audit ([`fig21`](figures/fig21_data_audit.png)) shows that the oil-price predictor `wtexas` is exactly zero in 40% of months; an EDA figure ([`fig23`](figures/fig23_eda_persistence.png)) shows persistence and fat tails.
- **Timing (pseudo-real-time):** predictors are lagged one month (inflation two months). Every forecast uses only earlier data. Hyper-parameters are chosen every January on the last 10 years of an expanding window (scaling, PCA and PLS loadings fitted on the training part only). **HA, OLS, the univariate regressions, the combination, ridge, lasso, elastic net, PCR and PLS are then re-fitted every month**; the random forest, XGBoost and the neural network once a year. The network uses chronological early stopping and is then re-trained on the full window. The data are the latest revised values, **not historical vintages**.
- **Models:** historical average (benchmark), kitchen-sink OLS, forecast combination, ridge, lasso, elastic net, PCR, PLS, random forest, XGBoost, a neural network (2 hidden layers, 5-seed average) and an ML ensemble. Grids are in the paper's appendix.
- **Statistical evaluation:** out-of-sample R² (Campbell & Thompson, 2008), Clark–West (2007) test with ordinary and Newey–West HAC standard errors, Holm adjustments within and across predictor sets, results by business cycle and decade, rolling R², cumulative squared-error plots.
- **Economic evaluation:** mean-variance investor, certainty-equivalent return gains, Sharpe ratios, drift-adjusted turnover, drawdowns; costs from 0 to 100 bp with break-even costs; block-bootstrap tests of CER and Sharpe differences; leverage cap, risk aversion 2 / 5, EWMA variance (before and after costs); sub-periods from 1990 and 2000; comparison with buy-and-hold.
- **Robustness:** negative-forecast restriction, 1965-start and 2021-end windows, post-1990 and post-2000 samples, combination variants, all models on a 30-year rolling window.

## Limitations

- Pseudo-real-time data (no historical vintages); the data file is a public copy of the 2023 workbook and should be checked against the official one.
- One validation scheme (10-year window); trees and the network re-fitted annually only; squared-error loss without winsorizing fat-tailed data.
- The neural network is simpler than Gu, Kelly & Xiu's (no batch normalization, no Huber loss, 5 seeds instead of 10), and its result depends on design choices (see the paper's discussion).
- The contribution of each of the 8 newer predictors was not analyzed; only the first Campbell–Thompson restriction is implemented; variable importance is in-sample (no out-of-sample SHAP).
- One-month horizon, US market only, borrowing at the T-bill rate (the 100% cap removes this assumption).

## What changed over three rounds of revision

Three rounds of revision changed the project, and open points are listed as limitations. Fixes included chronological early stopping for the network and re-training it on the full window, the NBER recession dates (103 instead of 113 recession months), monthly updating of the benchmark and of all cheap models, wider hyper-parameter grids, PLS as a supervised counterpart to PCR, HAC and Holm-adjusted inference, cost sensitivity with break-even costs, bootstrap tests of the economic gains, a buy-and-hold comparison and a rolling-window check for all models. The changes moved the results in both directions: the first round removed most of an apparent neural-network gain, and the last round made the 22-predictor network positive, which is why the paper treats that network's results as fragile.

## Repository structure

```
equity-premium-ml/
├── data/
│   ├── README.md                      # source, checksum, column mapping, audit notes
│   ├── raw/PredictorData2023.xlsx     # Goyal-Welch-Zafirov data (see data/README.md)
│   └── processed/monthly_panel.csv    # cleaned modeling panel (created by the code)
├── src/
│   ├── config.py          # paths, sample dates, predictor lists, constants
│   ├── data.py            # schema check, predictors and target with correct timing, recession dummy
│   ├── models.py          # recursive out-of-sample engine (expanding or rolling window) + all models
│   ├── evaluation.py      # R2_OS, Clark-West (+HAC, Holm), CER, costs, break-even, bootstrap tests
│   ├── plotting.py        # all 25 figures
│   ├── run_forecasts.py   # CLI: produce forecasts for one predictor set (and window)
│   └── analysis.py        # CLI: all tables and figures from saved forecasts
├── tests/test_pipeline.py # 19 automated checks (alignment, lags, look-ahead, recession dates, metrics)
├── notebooks/equity_premium_ml.ipynb   # commented, executed walk-through
├── results/               # forecasts (expanding and 30-year rolling), hyper-parameters, tables, reproducibility report
├── figures/               # 25 PNG figures
└── paper/                 # paper.pdf + LaTeX source in the ZHAW thesis template (main.tex, Chapters/, ...)
```

## How to reproduce

```bash
git clone https://github.com/andorvarsanyi/equity-premium-ml.git
cd equity-premium-ml
pip install -r requirements.txt        # pinned versions, tested on Python 3.13
python -m pytest -q                    # 19 checks, a few seconds

# 1. Out-of-sample forecasts (about 15-20 minutes each; results are already included in results/)
python -m src.run_forecasts --set classic
python -m src.run_forecasts --set extended
python -m src.run_forecasts --set classic --window 30     # rolling-window robustness check
python -m src.run_forecasts --set extended --window 30

# 2. Tables and figures
python -m src.analysis

# 3. Paper (optional, needs LaTeX)
cd paper
python make_tables.py
latexmk -pdf -jobname=paper main.tex
```

The paper can also be compiled on [Overleaf](https://www.overleaf.com/): upload the `paper/` folder together with `figures/` (keep the folder layout) and compile `main.tex` with pdfLaTeX.

Compare your numbers with [`results/reproducibility_report.md`](results/reproducibility_report.md). Neural-network and tree results can differ slightly across platforms and library versions; the other models should match closely.

## Skills demonstrated

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `neural networks` · `time-series validation` · `regularization` · `hypothesis testing (HAC, multiple testing, bootstrap)` · `portfolio construction` · `backtesting with transaction costs` · `data visualization` · `unit testing` · `LaTeX` · `reproducible research`

## References

- Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? *Review of Financial Studies*, 21(4), 1509–1531.
- Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291–311.
- Goyal, A., Welch, I., & Zafirov, A. (2024). A comprehensive 2022 look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 37(11), 3490–3557.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Rapach, D. E., Strauss, J. K., & Zhou, G. (2010). Out-of-sample equity premium prediction: Combination forecasts and links to the real economy. *Review of Financial Studies*, 23(2), 821–862.
- Welch, I., & Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 21(4), 1455–1508.

The full reference list is in the [paper](paper/paper.pdf).

## Author

**Andor Varsanyi**, MSc Banking and Finance, ZHAW School of Management and Law

## License

Code: MIT (see `LICENSE`). The paper layout uses the [ZHAW thesis template](https://github.com/matteodelucchi/ZHAW_thesis-template) by Matteo Delucchi and others (CC BY-NC-SA 3.0). The predictor data belong to their original authors (see `data/README.md`).
