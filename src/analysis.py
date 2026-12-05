"""
analysis.py
-----------
Loads the saved forecasts and produces every table and figure used in the
paper and the README.

    python -m src.analysis
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config
from . import evaluation as ev
from . import plotting as pl
from .data import build_panel, recession_indicator

MODELS = ["OLS", "COMB", "RIDGE", "LASSO", "ENET", "PCR", "PLS", "RF", "GBRT", "NN", "ENS"]
SETS = ["classic", "extended"]
TABLES = config.RESULTS / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def load_forecasts(set_name):
    folder = config.RESULTS / set_name
    fc = pd.read_csv(folder / "forecasts.csv", index_col="date", parse_dates=True)
    out = {"forecasts": fc}
    for name in ("hyperparams", "lasso_coefs", "train_r2"):
        out[name] = pd.read_csv(folder / f"{name}.csv", index_col="year")
    out["importance"] = pd.read_csv(folder / "importance.csv")
    return out


def in_sample_r2(panel, predictor, hac_lags=12):
    """Full-sample OLS R^2 (in %), the classic t-stat and a Newey-West (HAC) t-stat."""
    X = sm.add_constant(panel[[predictor]])
    res = sm.OLS(panel["eq_prem"], X).fit()
    hac = sm.OLS(panel["eq_prem"], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    return 100 * res.rsquared, res.tvalues[predictor], hac.tvalues[predictor]


def univariate_table(panel, fc, y):
    rows = []
    for v in config.EXTENDED_PREDICTORS:
        r2_is, t_is, t_hac = in_sample_r2(panel, v)
        t, p = ev.clark_west(y, fc[f"UNI_{v}"], fc["HA"])
        rows.append({"predictor": v, "R2_IS": r2_is, "t_IS": t_is, "t_IS_HAC": t_hac,
                     "R2_OS": 100 * ev.r2_oos(y, fc[f"UNI_{v}"], fc["HA"]), "CW_p": p})
    return pd.DataFrame(rows).set_index("predictor")


def robustness_table(panel, fcs, y, var_hat):
    """R^2_OS and CER gains under alternative choices."""
    rows = []
    for set_name, fc in fcs.items():
        # Campbell & Thompson (2008) restriction: negative forecasts set to zero.
        fc_ct = fc.copy()
        fc_ct[MODELS] = fc_ct[MODELS].clip(lower=0)
        w65 = y.index >= "1965-01-01"
        w65_21 = (y.index >= "1965-01-01") & (y.index <= "2021-12-31")
        to21 = y.index <= "2021-12-31"
        post90 = y.index >= "1990-01-01"
        post00 = y.index >= "2000-01-01"
        econ5 = ev.economic_table(fc, MODELS, panel.loc[y.index, "ret"], panel.loc[y.index, "rf"],
                                  var_hat, gamma=5)
        for m in MODELS:
            rows.append({
                "set": set_name, "model": m,
                "R2_OS_base": 100 * ev.r2_oos(y, fc[m], fc["HA"]),
                "R2_OS_CT": 100 * ev.r2_oos(y, fc_ct[m], fc["HA"]),
                "R2_OS_1965_2023": 100 * ev.r2_oos(y[w65], fc[m][w65], fc["HA"][w65]),
                "R2_OS_1965_2021": 100 * ev.r2_oos(y[w65_21], fc[m][w65_21], fc["HA"][w65_21]),
                "R2_OS_1957_2021": 100 * ev.r2_oos(y[to21], fc[m][to21], fc["HA"][to21]),
                "R2_OS_1990": 100 * ev.r2_oos(y[post90], fc[m][post90], fc["HA"][post90]),
                "R2_OS_2000": 100 * ev.r2_oos(y[post00], fc[m][post00], fc["HA"][post00]),
                "CER_gain_g5": econ5.loc[m, "CER_gain"],
            })
    return pd.DataFrame(rows).set_index(["set", "model"])


def combination_variants(fc, y, predictors):
    """Equal-weighted mean vs median vs 20%-trimmed mean of the univariate forecasts."""
    U = fc[[f"UNI_{v}" for v in predictors]].to_numpy()
    k = int(0.1 * U.shape[1])
    srt = np.sort(U, axis=1)
    variants = {"mean": U.mean(axis=1), "median": np.median(U, axis=1),
                "trimmed mean (10% each tail)": srt[:, k:U.shape[1] - k].mean(axis=1)}
    rows = {}
    for name, f in variants.items():
        t, p = ev.clark_west(y.to_numpy(), f, fc["HA"].to_numpy())
        rows[name] = {"R2_OS": 100 * ev.r2_oos(y.to_numpy(), f, fc["HA"].to_numpy()), "CW_p": p}
    return pd.DataFrame(rows).T


def data_audit(raw):
    """Coverage table of every predictor in the raw file (first/last date, zeros, source)."""
    from .data import build_predictors
    x = build_predictors(raw)
    readme = pd.read_excel(config.DATA_RAW, sheet_name="ReadMe").set_index("Name")
    rows = []
    for v in config.EXTENDED_PREDICTORS:
        s = x[v].dropna()
        rows.append({"predictor": v, "label": config.PREDICTOR_LABELS[v],
                     "first": f"{s.index[0]:%Y-%m}", "last": f"{s.index[-1]:%Y-%m}",
                     "n_obs": len(s), "n_missing_1927_2023": int(x.loc["1927":"2023", v].isna().sum()),
                     "n_exact_zero": int((s == 0).sum()), "share_zero_%": 100 * float((s == 0).mean())})
    return pd.DataFrame(rows).set_index("predictor"), x


def eda_stats(panel):
    """Mean, sd, skewness, excess kurtosis, lag-1 autocorrelation and ADF p-value (constant, AIC lags)."""
    from statsmodels.tsa.stattools import adfuller
    rows = {}
    for v in ["eq_prem"] + config.EXTENDED_PREDICTORS:
        s = panel[v].dropna()
        rows[v] = {"mean": s.mean(), "std": s.std(), "skew": s.skew(), "kurtosis": s.kurt(),
                   "rho1": s.autocorr(1), "ADF_p": adfuller(s, regression="c", autolag="AIC")[1]}
    return pd.DataFrame(rows).T


def rolling_window_table(fcs, y):
    """
    All models re-estimated on a 30-year ROLLING window (results/<set>_roll30, produced by
    `python -m src.run_forecasts --set <set> --window 30`), evaluated against the expanding-window
    historical average (the paper's benchmark) and against the rolling-window historical average.
    """
    rows = []
    for set_name in SETS:
        path = config.RESULTS / f"{set_name}_roll30" / "forecasts.csv"
        if not path.exists():
            continue
        rf_ = pd.read_csv(path, index_col="date", parse_dates=True).loc[y.index]
        for m in ["HA"] + MODELS:
            p = np.nan if m == "HA" else ev.clark_west(y.to_numpy(), rf_[m].to_numpy(), rf_["HA"].to_numpy())[1]
            rows.append({"set": set_name, "model": m,
                         "R2_OS_vs_expanding_HA": 100 * ev.r2_oos(y, rf_[m], fcs[set_name]["HA"]),
                         "R2_OS_expanding_model": 100 * ev.r2_oos(y, fcs[set_name][m], fcs[set_name]["HA"]),
                         "R2_OS_vs_rolling_HA": 100 * ev.r2_oos(y, rf_[m], rf_["HA"]),
                         "CW_p_vs_rolling_HA": p, "mean_forecast_ann_%": 1200 * rf_[m].mean()})
    return pd.DataFrame(rows).set_index(["set", "model"])


def subsample_economics(fcs, ret, rf, var_hat, starts=("1957", "1990", "2000")):
    """CER gains (gross and net of 50 bp) vs the HA strategy for evaluation periods starting later."""
    out = {}
    for s in SETS:
        for st in starts:
            sl = slice(st, None)
            fc = {m: fcs[s][m].loc[sl] for m in MODELS + ["HA"]}
            t = ev.economic_table(fc, MODELS, ret.loc[sl], rf.loc[sl], var_hat.loc[sl])
            out[(s, f"from {st}")] = t[["CER_gain", "CER_gain_net"]]
    return pd.concat(out, axis=1)


def main():
    panel = build_panel()
    res = {s: load_forecasts(s) for s in SETS}
    fcs = {s: res[s]["forecasts"] for s in SETS}
    idx = fcs["classic"].index
    y = panel.loc[idx, "eq_prem"]
    ret, rf = panel.loc[idx, "ret"], panel.loc[idx, "rf"]
    rec = recession_indicator(idx).to_numpy()
    var_hat = ev.variance_forecast(panel["eq_prem"], idx)

    # ---------------- Tables ----------------
    desc = panel[["eq_prem"] + config.EXTENDED_PREDICTORS].describe().T[["mean", "std", "min", "max"]]
    eda = eda_stats(panel)
    desc = desc.join(eda[["skew", "kurtosis", "rho1", "ADF_p"]])
    desc.to_csv(TABLES / "descriptive_stats.csv")
    pl.plot_eda_persistence(eda)

    uni = univariate_table(panel, fcs["extended"], y)
    uni.to_csv(TABLES / "univariate.csv")

    acc = {s: ev.accuracy_table(y.to_numpy(), {k: fcs[s][k].to_numpy() for k in fcs[s]},
                                MODELS + ["HA"], rec) for s in SETS}
    econ = {s: ev.economic_table(fcs[s], MODELS + ["HA"], ret, rf, var_hat) for s in SETS}
    wealth = {s: ev.wealth_paths(fcs[s], MODELS + ["HA"], ret, rf, var_hat) for s in SETS}
    wealth_net = {s: ev.wealth_paths(fcs[s], MODELS + ["HA"], ret, rf, var_hat, cost=config.TRANSACTION_COST) for s in SETS}
    for s in SETS:
        econ[s]["max_drawdown"] = [100 * ev.max_drawdown(wealth[s][m]) for m in econ[s].index]
        # Sharpe-ratio difference vs the HA strategy (before costs), block bootstrap p-value
        rp = {m: ev.portfolio_stats(ev.portfolio_weights(fcs[s][m], var_hat), ret, rf)["rp"] for m in MODELS + ["HA"]}
        econ[s]["Sharpe_diff_vs_HA"] = [ev.sharpe_diff_test(rp[m], rp["HA"], rf)[0] if m != "HA" else np.nan for m in econ[s].index]
        econ[s]["Sharpe_diff_p"] = [ev.sharpe_diff_test(rp[m], rp["HA"], rf)[1] if m != "HA" else np.nan for m in econ[s].index]
        # CER difference vs the HA strategy: block-bootstrap p-values, before and after 50 bp costs
        rpn = {m: ev.portfolio_stats(ev.portfolio_weights(fcs[s][m], var_hat), ret, rf, cost=config.TRANSACTION_COST)["rp"]
               for m in MODELS + ["HA"]}
        econ[s]["CER_gain_p"] = [ev.cer_diff_test(rp[m], rp["HA"])[1] if m != "HA" else np.nan for m in econ[s].index]
        econ[s]["CER_gain_net_p"] = [ev.cer_diff_test(rpn[m], rpn["HA"])[1] if m != "HA" else np.nan for m in econ[s].index]
        main_tab = acc[s].join(econ[s])
        main_tab.to_csv(TABLES / f"main_results_{s}.csv")

    bh = {"Sharpe": np.sqrt(12) * (ret - rf).mean() / (ret - rf).std(),
          "max_drawdown": 100 * ev.max_drawdown(wealth["classic"]["Buy & hold S&P 500"]),
          "CER": 100 * 12 * (ret.mean() - 0.5 * config.RISK_AVERSION * ret.var())}
    pd.Series(bh).to_csv(TABLES / "buy_and_hold.csv")

    # --- strategies side by side, including passive buy-and-hold and a no-leverage (cap 100%) version ---
    bh_rp = np.asarray(ret)
    cmp_rows = {"Buy & hold S&P 500": dict(CER=bh["CER"], Sharpe=bh["Sharpe"], max_drawdown=bh["max_drawdown"],
                                           turnover=0.0, avg_weight=1.0, ann_return=1200 * bh_rp.mean(),
                                           ann_vol=100 * np.sqrt(12) * bh_rp.std(ddof=1))}
    for s in SETS:
        for m in ("HA", "COMB", "NN", "ENS"):
            for cap in (1.5, 1.0):
                w = ev.portfolio_weights(fcs[s][m], var_hat, bounds=(0.0, cap))
                st = ev.portfolio_stats(w, ret, rf)
                wl = np.cumprod(1 + st["rp"])
                name = f"{m} ({s}, max {int(cap * 100)}%)" if m != "HA" or s == "classic" else None
                if name is None:
                    continue
                cmp_rows[name] = dict(CER=st["CER"], Sharpe=st["Sharpe"],
                                      max_drawdown=100 * float((wl / np.maximum.accumulate(wl) - 1).min()),
                                      turnover=st["turnover"], avg_weight=float(w.mean()),
                                      ann_return=1200 * st["rp"].mean(), ann_vol=100 * np.sqrt(12) * st["rp"].std(ddof=1))
    cmp_df = pd.DataFrame(cmp_rows).T
    cmp_df.to_csv(TABLES / "strategy_comparison.csv")
    hit150 = {s: float((ev.portfolio_weights(fcs[s]["HA"], var_hat) >= 1.5 - 1e-12).mean() * 100) for s in SETS}
    pd.Series(hit150, name="HA_share_months_at_150pct").to_csv(TABLES / "ha_leverage_share.csv")

    # --- additional checks suggested by the review of the first version ---
    audit, x_raw = data_audit(__import__("src.data", fromlist=["x"]).load_raw())
    audit.to_csv(TABLES / "data_audit.csv")
    pl.plot_data_audit(x_raw)
    cs = {s_: ev.cost_sensitivity(fcs[s_], MODELS, ret, rf, var_hat) for s_ in SETS}
    be = {s_: ev.breakeven_cost(fcs[s_], MODELS, ret, rf, var_hat) for s_ in SETS}
    for s_ in SETS:
        cs[s_].to_csv(TABLES / f"cost_sensitivity_{s_}.csv")
    pd.DataFrame(be).to_csv(TABLES / "breakeven_costs.csv")
    pl.plot_cost_sensitivity(cs["classic"], cs["extended"], be["classic"], be["extended"])
    rw = rolling_window_table(fcs, y)
    rw.to_csv(TABLES / "rolling_window.csv")
    scen = {s_: ev.scenario_table(fcs[s_], MODELS, panel["eq_prem"], ret, rf) for s_ in SETS}
    scen_net = {s_: ev.scenario_table(fcs[s_], MODELS, panel["eq_prem"], ret, rf, cost=config.TRANSACTION_COST) for s_ in SETS}
    scen_lvl = {s_: ev.scenario_table(fcs[s_], ["COMB", "NN", "ENS"], panel["eq_prem"], ret, rf, levels=True) for s_ in SETS}
    for s_ in SETS:
        scen[s_].to_csv(TABLES / f"investor_scenarios_{s_}.csv")
        scen_net[s_].to_csv(TABLES / f"investor_scenarios_net_{s_}.csv")
        scen_lvl[s_].to_csv(TABLES / f"investor_scenarios_levels_{s_}.csv")
    subsample_economics(fcs, ret, rf, var_hat).to_csv(TABLES / "economics_subsample.csv")
    # Holm adjustment across ALL model x predictor-set comparisons jointly (2 x 11 tests)
    joint = pd.concat({s_: acc[s_].drop(index="HA")[["CW_p", "CW_p_HAC"]] for s_ in SETS})
    joint["CW_p_Holm_joint"] = ev.holm_adjust(joint["CW_p"].to_numpy())
    joint["CW_p_HAC_Holm_joint"] = ev.holm_adjust(joint["CW_p_HAC"].to_numpy())
    joint.to_csv(TABLES / "holm_joint.csv")
    cv = pd.concat({s_: combination_variants(fcs[s_], y, config.CLASSIC_PREDICTORS if s_ == "classic"
                                             else config.EXTENDED_PREDICTORS) for s_ in SETS})
    cv.to_csv(TABLES / "combination_variants.csv")

    dec = ev.r2_by_period(y, fcs["classic"], MODELS)
    dec.to_csv(TABLES / "r2_by_decade_classic.csv")
    rob = robustness_table(panel, fcs, y, var_hat)
    rob.to_csv(TABLES / "robustness.csv")
    for s in SETS:
        res[s]["hyperparams"].to_csv(TABLES / f"hyperparams_{s}.csv")

    # ---------------- Figures ----------------
    pl.plot_equity_premium(panel)
    pl.plot_predictors(panel)
    pl.plot_correlation(panel)
    pl.plot_is_vs_oos(uni.loc[config.CLASSIC_PREDICTORS])
    pl.plot_cdsfe_grid(y, fcs["classic"], [f"UNI_{v}" for v in config.CLASSIC_PREDICTORS],
                       "fig05_cdsfe_univariate",
                       "Replicating Welch & Goyal (2008): univariate predictors vs the historical average",
                       labeler=lambda m: config.PREDICTOR_LABELS[m[4:]] + f" ({m[4:]})")
    pl.plot_r2_bars(acc, MODELS)
    pl.plot_cdsfe_two_sets(y, fcs, MODELS)
    pl.plot_business_cycle(acc["classic"], MODELS, "classic")
    pl.plot_forecasts(fcs["classic"], ["OLS", "COMB", "LASSO", "PCR", "RF", "GBRT", "NN", "ENS", "RIDGE"])
    pl.plot_rolling_r2(y, fcs["classic"], ["OLS", "COMB", "RF", "ENS"])
    pl.plot_decade_heatmap(dec)
    pl.plot_lasso_coefs(res["extended"]["lasso_coefs"])
    pl.plot_importance(res["extended"]["importance"])
    pl.plot_importance_time(res["extended"]["importance"], "RF")
    pl.plot_train_vs_test(res["classic"]["train_r2"], acc["classic"],
                          ["OLS", "RIDGE", "LASSO", "PCR", "RF", "GBRT", "NN"])
    pl.plot_hyperparams(res["classic"]["hyperparams"])
    pl.plot_weights(fcs["extended"], ["HA", "COMB", "NN", "ENS"], var_hat, set_name="extended")
    pl.plot_wealth(wealth["extended"], ["HA", "COMB", "NN", "ENS"], wealth_net["extended"])
    pl.plot_economic_bars(econ["classic"], MODELS)
    pl.plot_drawdowns(wealth["extended"], ["HA", "COMB", "NN", "ENS"])
    pl.plot_forecast_distribution(fcs["classic"], ["HA", "COMB", "OLS", "RIDGE", "LASSO", "PCR", "RF", "GBRT", "NN", "ENS"])
    pts = {}
    for nm in ["HA", "COMB", "NN", "ENS"]:
        st = ev.portfolio_stats(ev.portfolio_weights(fcs["extended"][nm], var_hat), ret, rf)
        pts[nm] = dict(ret=1200 * st["rp"].mean(), vol=100 * np.sqrt(12) * st["rp"].std(ddof=1), turnover=st["turnover"])
    pts["Buy & hold S&P 500"] = dict(ret=1200 * bh_rp.mean(), vol=100 * np.sqrt(12) * bh_rp.std(ddof=1), turnover=0.0)
    pl.plot_risk_return(pd.DataFrame(pts).T)

    return {"panel": panel, "acc": acc, "econ": econ, "uni": uni, "dec": dec, "rob": rob,
            "wealth": wealth, "bh": bh, "res": res, "cmp": cmp_df, "be": be, "rw": rw}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    out = main()
    pd.set_option("display.width", 200)
    for s in SETS:
        print(f"\n=== {s} ===")
        print(out["acc"][s].round(3))
        print(out["econ"][s].round(3))
    print("\nUnivariate:\n", out["uni"].round(3))
    print("\nRobustness:\n", out["rob"].round(3))
    print("\nBuy & hold:", out["bh"])
    print("\nStrategy comparison:\n", out["cmp"].round(2))
    print("\nBreak-even costs (bp):\n", pd.DataFrame(out["be"]).round(1))
    print("\nRolling windows:\n", out["rw"].round(2))
