"""
config.py
---------
Central place for all paths, sample dates and modeling constants.
Changing a value here changes it everywhere in the project, which keeps the
notebook, the scripts and the paper consistent.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]          # repository root
DATA_RAW = ROOT / "data" / "raw" / "PredictorData2023.xlsx"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

for _p in (DATA_PROCESSED, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Sample design
# --------------------------------------------------------------------------
# The first target month is 1927-01 (predictors observed at the end of 1926-12).
# The first 30 years are used only for estimation; forecasts start in 1957-01.
# NOTE: this is our own choice (a longer evaluation period). Rapach, Strauss & Zhou
# (2010) start their out-of-sample period in 1965, so a 1965-start robustness check
# is reported separately for comparability with that paper.
SAMPLE_START = "1927-01"
OOS_START = "1957-01"
SAMPLE_END = "2023-12"

# Hyper-parameters are chosen on the last VALIDATION_MONTHS of every
# estimation window (a "train / validation" split that respects time order).
VALIDATION_MONTHS = 120

# Models are re-estimated once a year (every January) using all data
# available up to the previous December (expanding window).
REFIT_EVERY_MONTHS = 12

# Mean-variance investor used for the economic evaluation.
RISK_AVERSION = 3.0
VAR_WINDOW = 60              # months of past excess returns used to estimate variance
WEIGHT_BOUNDS = (0.0, 1.5)   # no short selling, at most 50% leverage
TRANSACTION_COST = 0.0050    # 50 bp per unit of turnover (robustness check)

RANDOM_SEED = 42

# --------------------------------------------------------------------------
# Predictors
# --------------------------------------------------------------------------
# The 14 "classic" monthly predictors of Welch & Goyal (2008).
CLASSIC_PREDICTORS = [
    "dp",    # log dividend-price ratio
    "dy",    # log dividend yield
    "ep",    # log earnings-price ratio
    "de",    # log dividend-payout ratio
    "svar",  # stock variance (sum of squared daily returns)
    "bm",    # book-to-market ratio (Dow Jones Industrial Average)
    "ntis",  # net equity expansion
    "tbl",   # 3-month Treasury-bill rate
    "lty",   # long-term government bond yield
    "ltr",   # long-term government bond return
    "tms",   # term spread (lty - tbl)
    "dfy",   # default yield spread (BAA - AAA)
    "dfr",   # default return spread (corporate - government bond return)
    "infl",  # CPI inflation (lagged one extra month for publication delay)
]

# Additional monthly predictors from Goyal, Welch & Zafirov (2024) that are
# available from 1926 and do NOT require full-sample re-estimation
# (variables flagged "needs recomputation" in the data file are excluded to
# avoid look-ahead bias).
NEW_PREDICTORS = [
    "avgcor",  # average correlation of stock returns (Pollet & Wilson, 2010)
    "dtoy",    # distance of the Dow to its 52-week high (Li & Yu, 2012)
    "dtoat",   # distance of the Dow to its all-time high (Li & Yu, 2012)
    "skvw",    # average stock skewness
    "tail",    # cross-sectional tail risk (Kelly & Jiang, 2014)
    "rdsp",    # stock return dispersion
    "wtexas",  # oil price changes (Driesprong et al., 2008)
    "lzrt",    # illiquidity measure
]

EXTENDED_PREDICTORS = CLASSIC_PREDICTORS + NEW_PREDICTORS

PREDICTOR_LABELS = {
    "dp": "Dividend-price ratio", "dy": "Dividend yield",
    "ep": "Earnings-price ratio", "de": "Dividend payout",
    "svar": "Stock variance", "bm": "Book-to-market",
    "ntis": "Net equity expansion", "tbl": "T-bill rate",
    "lty": "Long-term yield", "ltr": "Long-term return",
    "tms": "Term spread", "dfy": "Default yield spread",
    "dfr": "Default return spread", "infl": "Inflation",
    "avgcor": "Avg. stock correlation", "dtoy": "Dow to 52-week high",
    "dtoat": "Dow to all-time high", "skvw": "Avg. stock skewness",
    "tail": "Tail risk", "rdsp": "Return dispersion",
    "wtexas": "Oil price change", "lzrt": "Illiquidity",
}

# --------------------------------------------------------------------------
# NBER US business-cycle recessions (peak month, trough month).
# Recession months are defined as the month after the peak through the trough.
# Source: https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions
# --------------------------------------------------------------------------
NBER_RECESSIONS = [
    ("1926-10", "1927-11"), ("1929-08", "1933-03"), ("1937-05", "1938-06"),
    ("1945-02", "1945-10"), ("1948-11", "1949-10"), ("1953-07", "1954-05"),
    ("1957-08", "1958-04"), ("1960-04", "1961-02"), ("1969-12", "1970-11"),
    ("1973-11", "1975-03"), ("1980-01", "1980-07"), ("1981-07", "1982-11"),
    ("1990-07", "1991-03"), ("2001-03", "2001-11"), ("2007-12", "2009-06"),
    ("2020-02", "2020-04"),
]

# --------------------------------------------------------------------------
# Display names and colours for the models (used in tables and charts)
# --------------------------------------------------------------------------
MODEL_LABELS = {
    "HA": "Historical average",
    "OLS": "OLS kitchen sink",
    "COMB": "Forecast combination",
    "RIDGE": "Ridge",
    "LASSO": "Lasso",
    "ENET": "Elastic net",
    "PCR": "Principal components",
    "PLS": "Partial least squares",
    "RF": "Random forest",
    "GBRT": "Gradient boosting",
    "NN": "Neural network",
    "ENS": "ML ensemble",
}
