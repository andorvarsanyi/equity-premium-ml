# Data: provenance, schema and audit

## Source
The raw file `raw/PredictorData2023.xlsx` is the **2023 vintage** of the monthly / quarterly /
annual equity-premium predictor file of **Amit Goyal** (official page:
https://sites.google.com/view/agoyal145), used in:

> Goyal, A., Welch, I., & Zafirov, A. (2024). A comprehensive 2022 look at the empirical
> performance of equity premium prediction. *Review of Financial Studies*, 37(11), 3490-3557.

Note that the 2024 article's own evaluation sample ends in 2021; this project uses the later
2023 data vintage and therefore extends the sample to December 2023.

**How the file was obtained.** The copy in this repository was taken from a public GitHub
repository that stores the 2023 workbook (I could not reach the official site from my build
environment). I have not been able to compare it with the original file. **Before relying on
the results, download the file from the official page yourself and check that the checksum
below (or at least the headline numbers in `results/reproducibility_report.md`) match.**
Only the `Monthly` and `ReadMe` sheets are used. Redistribution terms are set by the data
owner; if in doubt, delete the file and download it from the official page into `raw/`.

| Item | Value |
|---|---|
| File | `raw/PredictorData2023.xlsx` |
| SHA-256 | `e7bf76e7c3b56566b1c6aec75264b7efbd0b68bd642cd2758c495afb7f20becb` |
| Monthly sheet | 1,836 monthly rows (1871-01 to 2023-12), 57 columns; used sample 1927-01 to 2023-12 |
| Schema check | `src/data.py::load_raw` raises an error naming any missing column |

## Column mapping (raw name -> use in this project)
| Raw column | Meaning | Used for |
|---|---|---|
| `ret` | CRSP S&P 500 total return incl. dividends | target (minus `Rfree`) and portfolio exercise |
| `Rfree` | risk-free (T-bill) return | target and portfolio exercise |
| `price`, `d12`, `e12` | index level, 12-month dividends and earnings | log `dp`, `dy`, `ep`, `de` |
| `b/m`, `ntis`, `svar` | book-to-market, net equity expansion, stock variance | predictors `bm`, `ntis`, `svar` |
| `tbl`, `lty`, `ltr`, `corpr`, `AAA`, `BAA` | rates and bond returns | `tbl`, `lty`, `ltr`, `tms`=lty-tbl, `dfy`=BAA-AAA, `dfr`=corpr-ltr |
| `infl` | CPI inflation | `infl`, lagged one extra month (publication delay) |
| `avgcor`, `dtoy`, `dtoat`, `skvw`, `tail`, `rdsp`, `wtexas`, `lzrt` | newer predictors | extended set |

Older vintages of the workbook use other names (for example `CRSP_SPvw` for the market
return); `load_raw` will stop with a clear message rather than silently mis-map them.

## Audit of the eight newer predictors
Coverage per predictor (first/last date, missing values, exact zeros) is written to
`results/tables/data_audit.csv` and drawn in `figures/fig21_data_audit.png`. Key points:
* All eight have data from 1926-1927 to 2023-12 in this file, and no missing values in the
  1927-2023 modeling sample (the ReadMe sheet of the workbook lists sample starts between
  1926-01 and 1926-09).
* **`wtexas` (oil price changes) is exactly zero in about 40% of months**, mostly before the
  1980s. The series appears to be built from administered or posted prices in the early
  decades, so early values carry little information and are not comparable with the later
  market-price changes. I have not been able to trace its construction, so treat this
  predictor with caution. It is one of the 8 extra variables, so its influence is limited to
  the extended set.
* The eight variables were chosen because they are available monthly from 1926 and do not
  require full-sample re-estimation (no look-ahead). The choice was made before looking at
  forecasting results, but it is a subset of the newer predictors in Goyal, Welch & Zafirov (2024).

## Timing and "real-time" caveat
Predictors are lagged one month (inflation two months). This removes the most obvious
look-ahead but is **not a true real-time vintage dataset**: some series (accounting-based
ones, revised macro data) may have been revised or published later than assumed. The design
is therefore described in the paper as a *pseudo-real-time expanding-window* forecast.
