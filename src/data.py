"""
data.py
-------
Loads the Goyal-Welch-Zafirov monthly predictor file and turns it into a
clean modeling panel:

    row t  ->  predictors observed at the END of month t
               target = equity premium realised DURING month t+1

Keeping the one-month shift in a single place prevents look-ahead bias:
every model only ever sees information that was available when the
forecast would have been made.
"""

import numpy as np
import pandas as pd

from . import config


# Columns of the raw 'Monthly' sheet that this project uses, with their meaning.
# (In the 2023 vintage the CRSP S&P 500 total return is stored as `ret` and the
# risk-free return as `Rfree`; older vintages of the file used other names.)
REQUIRED_RAW_COLUMNS = {
    "yyyymm": "month, YYYYMM",
    "price": "S&P 500 index level", "d12": "12-month moving sum of dividends",
    "e12": "12-month moving sum of earnings", "ret": "CRSP S&P 500 total return incl. dividends",
    "Rfree": "risk-free (T-bill) return", "b/m": "Dow Jones book-to-market",
    "tbl": "3-month T-bill rate", "lty": "long-term government bond yield",
    "ltr": "long-term government bond return", "corpr": "corporate bond return",
    "AAA": "AAA bond yield", "BAA": "BAA bond yield", "svar": "stock variance",
    "ntis": "net equity expansion", "infl": "CPI inflation",
    **{c: "newer predictor (Goyal, Welch & Zafirov, 2024)" for c in config.NEW_PREDICTORS},
}


def load_raw(path=config.DATA_RAW) -> pd.DataFrame:
    """Read the 'Monthly' sheet, check its schema and index it by month-end dates."""
    raw = pd.read_excel(path, sheet_name="Monthly")
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise KeyError(
            f"Raw file {path} lacks required columns {missing}. This project was built on "
            "the 2023 vintage of Amit Goyal's file (see data/README.md); other vintages may "
            "use different column names (e.g. CRSP_SPvw instead of ret).")
    raw["date"] = pd.to_datetime(raw["yyyymm"].astype(int).astype(str), format="%Y%m")
    raw["date"] = raw["date"] + pd.offsets.MonthEnd(0)
    return raw.set_index("date").drop(columns="yyyymm")


def build_predictors(raw: pd.DataFrame) -> pd.DataFrame:
    """Construct the predictor variables exactly as in Welch & Goyal (2008)."""
    x = pd.DataFrame(index=raw.index)

    # Valuation ratios in logs (12-month moving sums of dividends/earnings).
    x["dp"] = np.log(raw["d12"]) - np.log(raw["price"])
    x["dy"] = np.log(raw["d12"]) - np.log(raw["price"].shift(1))
    x["ep"] = np.log(raw["e12"]) - np.log(raw["price"])
    x["de"] = np.log(raw["d12"]) - np.log(raw["e12"])

    # Risk, issuance and book-to-market.
    x["svar"] = raw["svar"]
    x["bm"] = raw["b/m"]
    x["ntis"] = raw["ntis"]

    # Interest-rate variables.
    x["tbl"] = raw["tbl"]
    x["lty"] = raw["lty"]
    x["ltr"] = raw["ltr"]
    x["tms"] = raw["lty"] - raw["tbl"]
    x["dfy"] = raw["BAA"] - raw["AAA"]
    x["dfr"] = raw["corpr"] - raw["ltr"]

    # CPI for month t is only published in month t+1, so it is lagged once
    # more to make sure it is known when the forecast is made.
    x["infl"] = raw["infl"].shift(1)

    # Newer predictors from Goyal, Welch & Zafirov (2024).
    for col in config.NEW_PREDICTORS:
        x[col] = raw[col]

    return x


def build_target(raw: pd.DataFrame) -> pd.Series:
    """Monthly equity premium: S&P 500 total return minus the risk-free rate."""
    return (raw["ret"] - raw["Rfree"]).rename("eq_prem")


def build_panel(path=config.DATA_RAW, save=True) -> pd.DataFrame:
    """
    Return a DataFrame indexed by the TARGET month with columns
        eq_prem   : excess return realised in that month
        ret, rf   : total market return and risk-free rate of that month
        <x>       : predictors observed at the end of the PREVIOUS month
    """
    raw = load_raw(path)
    x = build_predictors(raw)
    y = build_target(raw)

    # Shift predictors forward by one month so that each row pairs the
    # predictors known at t with the return of t+1.
    panel = pd.concat(
        [y, raw["ret"].rename("ret"), raw["Rfree"].rename("rf"), x.shift(1)], axis=1
    )
    panel = panel.loc[config.SAMPLE_START:config.SAMPLE_END]

    cols = ["eq_prem", "ret", "rf"] + config.EXTENDED_PREDICTORS
    panel = panel[cols]

    missing = panel.isna().sum()
    if missing.any():
        raise ValueError(f"Unexpected missing values:\n{missing[missing > 0]}")

    if save:
        panel.to_csv(config.DATA_PROCESSED / "monthly_panel.csv", index_label="date")
    return panel


def recession_indicator(index: pd.DatetimeIndex) -> pd.Series:
    """1 if the month is an NBER recession month (after peak through trough)."""
    rec = pd.Series(0, index=index, name="recession")
    for peak, trough in config.NBER_RECESSIONS:
        start = pd.Timestamp(peak) + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(1)  # month AFTER the peak month
        end = pd.Timestamp(trough) + pd.offsets.MonthEnd(0)
        rec.loc[(rec.index >= start) & (rec.index <= end)] = 1
    return rec


if __name__ == "__main__":
    p = build_panel()
    print(p.shape, p.index.min().date(), p.index.max().date())
    print(p.describe().T.round(4))
