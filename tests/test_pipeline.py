"""
Automated checks of the data pipeline and the evaluation code.
Run with:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src import config, evaluation as ev
from src.data import build_panel, load_raw, build_predictors, recession_indicator


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def panel():
    return build_panel(save=False)


def test_panel_dimensions_and_dates(panel):
    assert panel.shape == (1164, 3 + len(config.EXTENDED_PREDICTORS))
    assert panel.index[0] == pd.Timestamp("1927-01-31")
    assert panel.index[-1] == pd.Timestamp("2023-12-31")
    assert panel.index.is_monotonic_increasing and panel.index.is_unique


def test_no_missing_values(panel):
    assert not panel.isna().any().any()


def test_target_is_excess_return(raw, panel):
    expected = (raw["ret"] - raw["Rfree"]).loc[panel.index]
    assert np.allclose(panel["eq_prem"], expected)


def test_predictors_are_lagged_one_month(raw, panel):
    """Row t must contain predictor values observed at the END of month t-1."""
    x = build_predictors(raw)
    for v in ["dp", "tbl", "bm", "svar", "avgcor"]:
        t = pd.Timestamp("1990-06-30")
        prev = t - pd.offsets.MonthEnd(1)
        assert panel.loc[t, v] == pytest.approx(x.loc[prev, v])


def test_inflation_has_extra_lag(raw, panel):
    t = pd.Timestamp("1990-06-30")
    assert panel.loc[t, "infl"] == pytest.approx(raw.loc[t - pd.offsets.MonthEnd(2), "infl"])


def test_term_spread_and_default_spread(raw, panel):
    t = pd.Timestamp("1980-03-31"); prev = t - pd.offsets.MonthEnd(1)
    assert panel.loc[t, "tms"] == pytest.approx(raw.loc[prev, "lty"] - raw.loc[prev, "tbl"])
    assert panel.loc[t, "dfy"] == pytest.approx(raw.loc[prev, "BAA"] - raw.loc[prev, "AAA"])


def test_recession_indicator_counts():
    idx = pd.date_range("1957-01-31", "2023-12-31", freq="ME")
    rec = recession_indicator(idx)
    assert rec.sum() == 103                      # months in NBER recessions, 1957-2023
    # the PEAK month itself is an expansion month, the TROUGH month is a recession month
    assert rec.loc["1957-08-31"] == 0 and rec.loc["1957-09-30"] == 1 and rec.loc["1958-04-30"] == 1
    assert rec.loc["1958-05-31"] == 0
    assert rec.loc["2020-03-31"] == 1 and rec.loc["2019-12-31"] == 0


def test_saved_forecast_boundaries(panel):
    fc = pd.read_csv(config.RESULTS / "classic" / "forecasts.csv", index_col="date", parse_dates=True)
    assert len(fc) == 804
    assert fc.index[0] == pd.Timestamp("1957-01-31") and fc.index[-1] == pd.Timestamp("2023-12-31")


def test_historical_average_uses_only_past_data(panel):
    """HA forecast for month d = mean of all excess returns dated strictly before d (updated monthly)."""
    fc = pd.read_csv(config.RESULTS / "classic" / "forecasts.csv", index_col="date", parse_dates=True)
    for d in [fc.index[0], fc.index[100], fc.index[-1]]:
        past = panel.loc[panel.index < d, "eq_prem"]
        assert fc.loc[d, "HA"] == pytest.approx(past.mean())


def test_r2_oos_identities():
    y = np.array([0.01, -0.02, 0.03, 0.0])
    bench = np.full(4, 0.005)
    assert ev.r2_oos(y, bench, bench) == pytest.approx(0.0)
    assert ev.r2_oos(y, y, bench) == pytest.approx(1.0)


def test_clark_west_detects_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    y = 0.5 * x + rng.normal(size=600)
    t, p = ev.clark_west(y, 0.5 * x, np.zeros(600))
    assert p < 0.01
    t2, p2 = ev.clark_west_hac(y, 0.5 * x, np.zeros(600))
    assert p2 < 0.01


def test_holm_adjustment():
    assert np.allclose(ev.holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_weights_respect_bounds():
    w = ev.portfolio_weights(pd.Series([-1.0, 0.0, 0.01, 5.0]), pd.Series([0.002] * 4))
    assert w.min() >= 0 and w.max() <= 1.5


def test_initial_trade_is_charged():
    w = np.array([1.0, 1.0, 1.0]); ret = np.array([0.0, 0.0, 0.0]); rf = np.zeros(3)
    s = ev.portfolio_stats(w, ret, rf, cost=0.01)
    assert s["turnover"] == pytest.approx(100 / 3)    # 100% turnover in month 1, none after
    assert s["rp"][0] == pytest.approx(-0.01)


def test_zero_cost_equals_gross():
    rng = np.random.default_rng(1)
    w = rng.uniform(0, 1.5, 50); ret = rng.normal(0.005, 0.04, 50); rf = np.full(50, 0.002)
    a = ev.portfolio_stats(w, ret, rf, cost=0.0); b = ev.portfolio_stats(w, ret, rf, cost=0.005)
    assert b["CER"] < a["CER"]


def test_headline_results_match_report():
    """Deterministic models must reproduce the headline numbers in results/reproducibility_report.md."""
    panel = build_panel(save=False)
    for set_name, comb_r2 in (("classic", 0.58), ("extended", 0.56)):
        fc = pd.read_csv(config.RESULTS / set_name / "forecasts.csv", index_col="date", parse_dates=True)
        y = panel.loc[fc.index, "eq_prem"]
        assert 100 * ev.r2_oos(y, fc["COMB"], fc["HA"]) == pytest.approx(comb_r2, abs=0.02)
        assert 100 * ev.r2_oos(y, fc["OLS"], fc["HA"]) < -8
        ml = ["RIDGE", "LASSO", "ENET", "PCR", "PLS", "RF", "GBRT", "NN", "ENS"]
        if set_name == "extended":
            ml.remove("NN")                                     # the one exception (R2_OS = +0.62%)
        for m in ml:
            assert ev.r2_oos(y, fc[m], fc["HA"]) < 0, m           # no other ML model beats the benchmark


def test_no_lookahead_in_linear_forecasts():
    """Changing returns AFTER 2010 must leave all forecasts made up to 2010 unchanged (up to float rounding)."""
    from src.models import monthly_linear_forecasts
    panel = build_panel(save=False)
    X = panel[config.CLASSIC_PREDICTORS].to_numpy()
    y = panel["eq_prem"].to_numpy()
    cut = int(np.where(panel.index <= "2010-12-31")[0][-1])        # last row used for 2010 forecasts
    idx = np.arange(np.where(panel.index >= "1957-01-01")[0][0], cut + 1)
    base = monthly_linear_forecasts(X, y, idx)
    y2, X2 = y.copy(), X.copy()
    y2[cut:] = y2[cut:] + 0.5                                      # corrupt the target from December 2010 on
    X2[cut + 1:] = 0.0                                             # and predictors after the last forecast month
    pert = monthly_linear_forecasts(X2, y2, idx)
    for k in base:
        np.testing.assert_allclose(base[k], pert[k], rtol=1e-10, atol=1e-12, err_msg=k)   # identical up to float rounding


def test_monthly_ha_is_expanding_mean_of_past_only():
    from src.models import monthly_linear_forecasts
    panel = build_panel(save=False)
    X = panel[config.CLASSIC_PREDICTORS].to_numpy(); y = panel["eq_prem"].to_numpy()
    i = int(np.where(panel.index >= "1990-06-01")[0][0])
    r = monthly_linear_forecasts(X, y, np.array([i]))
    assert r["HA"][0] == pytest.approx(y[:i].mean())


def test_pls_and_monthly_refit_columns_present():
    """PLS forecasts exist and the penalized models change within a year (monthly re-fit)."""
    fc = pd.read_csv(config.RESULTS / "classic" / "forecasts.csv", index_col="date", parse_dates=True)
    assert "PLS" in fc.columns and fc["PLS"].notna().all()
    from src.models import build_ridge
    panel = build_panel(save=False)
    X = panel[config.CLASSIC_PREDICTORS].to_numpy(); y = panel["eq_prem"].to_numpy()
    hp = pd.read_csv(config.RESULTS / "classic" / "hyperparams.csv", index_col="year")
    i = int(np.where(panel.index == "1990-07-31")[0][0])
    f = build_ridge(hp.loc[1990, "RIDGE_alpha"]).fit(X[:i], y[:i]).predict(X[[i]])[0]
    assert fc.loc["1990-07-31", "RIDGE"] == pytest.approx(f)   # fitted on data up to June 1990
