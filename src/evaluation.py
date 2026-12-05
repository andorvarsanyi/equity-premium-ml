"""
evaluation.py
-------------
Statistical and economic evaluation of the out-of-sample forecasts.

Statistical:
    * Out-of-sample R^2 relative to the historical average (Campbell & Thompson, 2008)
    * Clark & West (2007) MSFE-adjusted test for nested models (one-sided)
    * Cumulative difference in squared forecast errors (Welch & Goyal, 2008)
    * R^2_OS in NBER expansions vs recessions (Rapach, Strauss & Zhou, 2010)

Economic:
    * Mean-variance investor with relative risk aversion gamma who splits wealth
      between the S&P 500 and T-bills; certainty-equivalent return (CER) gain,
      Sharpe ratio, turnover, and CER gain net of transaction costs
      (Campbell & Thompson, 2008; Rapach, Strauss & Zhou, 2010).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config


# --------------------------------------------------------------------------
# Statistical accuracy
# --------------------------------------------------------------------------
def r2_oos(y, f_model, f_bench):
    """Out-of-sample R^2: 1 - MSFE(model) / MSFE(benchmark). Positive = beats benchmark."""
    y, f_model, f_bench = map(np.asarray, (y, f_model, f_bench))
    return 1.0 - np.sum((y - f_model) ** 2) / np.sum((y - f_bench) ** 2)


def clark_west(y, f_model, f_bench):
    """
    Clark & West (2007) MSFE-adjusted statistic. Tests H0: MSFE(bench) <= MSFE(model)
    against H1: MSFE(bench) > MSFE(model). Returns (t-statistic, one-sided p-value).
    The adjustment corrects for the noise that comes from estimating parameters
    that are zero under the null, which makes the plain MSFE comparison too harsh
    on the larger model.
    """
    y, f_model, f_bench = map(np.asarray, (y, f_model, f_bench))
    adj = (y - f_bench) ** 2 - ((y - f_model) ** 2 - (f_bench - f_model) ** 2)
    if np.allclose(adj.std(), 0):
        return np.nan, np.nan
    t = adj.mean() / (adj.std(ddof=1) / np.sqrt(len(adj)))
    return float(t), float(1 - stats.norm.cdf(t))


def cdsfe(y, f_model, f_bench):
    """Cumulative (benchmark SFE - model SFE). Rising line = model is doing better."""
    y, f_model, f_bench = map(np.asarray, (y, f_model, f_bench))
    return np.cumsum((y - f_bench) ** 2 - (y - f_model) ** 2)


def clark_west_hac(y, f_model, f_bench, lags=None):
    """
    Clark-West test with a Newey-West (HAC) standard error. The adjusted loss
    differential is regressed on a constant; the t-statistic of the constant is
    the test statistic. Robust to heteroskedasticity and serial correlation of
    the differential. Returns (t-statistic, one-sided p-value).
    """
    import statsmodels.api as sm
    y, f_model, f_bench = map(np.asarray, (y, f_model, f_bench))
    adj = (y - f_bench) ** 2 - ((y - f_model) ** 2 - (f_bench - f_model) ** 2)
    if np.allclose(adj.std(), 0):
        return np.nan, np.nan
    n = len(adj)
    lags = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    res = sm.OLS(adj, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    t = float(res.tvalues[0])
    return t, float(1 - stats.norm.cdf(t))


def holm_adjust(pvals):
    """Holm (1979) step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def accuracy_table(y, fc, models, recession=None, bench="HA"):
    """R^2_OS (in %), Clark-West p-values and (optionally) R^2_OS by business cycle."""
    rows = []
    for m in models:
        t, p = clark_west(y, fc[m], fc[bench])
        _, p_hac = clark_west_hac(y, fc[m], fc[bench])
        row = {"model": m, "R2_OS": 100 * r2_oos(y, fc[m], fc[bench]), "CW_t": t, "CW_p": p,
               "CW_p_HAC": p_hac, "hit_rate": 100 * np.mean(np.sign(fc[m]) == np.sign(y))}
        if recession is not None:
            for label, mask in (("R2_OS_exp", recession == 0), ("R2_OS_rec", recession == 1)):
                row[label] = 100 * r2_oos(y[mask], fc[m][mask], fc[bench][mask])
        rows.append(row)
    out = pd.DataFrame(rows).set_index("model")
    tested = [m for m in out.index if m != bench]
    out.loc[tested, "CW_p_Holm"] = holm_adjust(out.loc[tested, "CW_p"].fillna(1.0).to_numpy())
    out.loc[tested, "CW_p_HAC_Holm"] = holm_adjust(out.loc[tested, "CW_p_HAC"].fillna(1.0).to_numpy())
    return out


def rolling_r2_oos(y, f_model, f_bench, window=120):
    """R^2_OS computed over a rolling window of `window` months."""
    e_m = (y - f_model) ** 2
    e_b = (y - f_bench) ** 2
    return 1 - e_m.rolling(window).sum() / e_b.rolling(window).sum()


def r2_by_period(y, fc, models, bench="HA"):
    """R^2_OS by decade (or any pandas frequency) for a heat-map."""
    groups = y.index.year // 10 * 10
    out = {}
    for decade in sorted(set(groups)):
        mask = groups == decade
        out[f"{decade}s"] = {m: 100 * r2_oos(y[mask], fc[m][mask], fc[bench][mask]) for m in models}
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Economic value: mean-variance asset allocation
# --------------------------------------------------------------------------
def variance_forecast(eq_prem_full: pd.Series, index, window=config.VAR_WINDOW):
    """
    Variance of the equity premium estimated from the previous `window` months
    (only past data: the estimate used for month t ends in month t-1).
    """
    var = eq_prem_full.rolling(window).var().shift(1)
    return var.reindex(index)


def portfolio_weights(forecast, var_hat, gamma=config.RISK_AVERSION, bounds=config.WEIGHT_BOUNDS):
    """Optimal mean-variance equity weight w = f / (gamma * sigma^2), clipped to bounds."""
    return np.clip(forecast / (gamma * var_hat), *bounds)


def portfolio_stats(w, ret, rf, gamma=config.RISK_AVERSION, cost=0.0):
    """
    Monthly portfolio return, annualized CER, Sharpe ratio, average turnover.
    Turnover accounts for the drift of the weight during the month.
    """
    w, ret, rf = map(np.asarray, (w, ret, rf))
    rp_gross = rf + w * (ret - rf)

    # Weight just before rebalancing = last month's weight after market moves.
    # The portfolio starts fully in T-bills, so the first allocation is charged too.
    drifted = np.r_[0.0, w[:-1] * (1 + ret[:-1]) / (1 + rp_gross[:-1])]
    turnover = np.abs(w - drifted)
    rp = rp_gross - cost * turnover

    excess = rp - rf
    cer = 12 * (rp.mean() - 0.5 * gamma * rp.var(ddof=1))
    sharpe = np.sqrt(12) * excess.mean() / excess.std(ddof=1)
    return {"rp": rp, "CER": 100 * cer, "Sharpe": sharpe, "turnover": 100 * turnover.mean()}


def economic_table(fc, models, ret, rf, var_hat, gamma=config.RISK_AVERSION,
                   cost=config.TRANSACTION_COST, bench="HA"):
    """CER gains (annualized %, vs HA), Sharpe ratios and turnover for every model."""
    base = portfolio_stats(portfolio_weights(fc[bench], var_hat, gamma), ret, rf, gamma)
    base_tc = portfolio_stats(portfolio_weights(fc[bench], var_hat, gamma), ret, rf, gamma, cost)
    rows = []
    for m in models:
        w = portfolio_weights(fc[m], var_hat, gamma)
        s = portfolio_stats(w, ret, rf, gamma)
        s_tc = portfolio_stats(w, ret, rf, gamma, cost)
        rows.append({
            "model": m, "CER": s["CER"], "CER_gain": s["CER"] - base["CER"],
            "CER_gain_net": s_tc["CER"] - base_tc["CER"], "Sharpe": s["Sharpe"],
            "turnover": s["turnover"], "avg_weight": float(np.mean(w)),
        })
    return pd.DataFrame(rows).set_index("model")


def wealth_paths(fc, models, ret, rf, var_hat, gamma=config.RISK_AVERSION, cost=0.0):
    """Cumulative wealth of each strategy (after proportional costs `cost`), plus buy-and-hold equity and T-bills."""
    out = {m: np.cumprod(1 + portfolio_stats(portfolio_weights(fc[m], var_hat, gamma),
                                             ret, rf, gamma, cost)["rp"]) for m in models}
    out["Buy & hold S&P 500"] = np.cumprod(1 + np.asarray(ret))
    out["T-bills"] = np.cumprod(1 + np.asarray(rf))
    return pd.DataFrame(out, index=ret.index)


def max_drawdown(wealth: pd.Series):
    return float((wealth / wealth.cummax() - 1).min())


def variance_forecast_ewma(eq_prem_full: pd.Series, index, alpha=0.06, min_periods=60):
    """Exponentially weighted variance (RiskMetrics-style, alpha = 1 - lambda), past data only."""
    var = eq_prem_full.ewm(alpha=alpha, min_periods=min_periods).var().shift(1)
    return var.reindex(index)


def cost_sensitivity(fc, models, ret, rf, var_hat, costs_bp=(0, 2, 5, 10, 15, 25, 35, 50, 75, 100),
                     gamma=config.RISK_AVERSION, bench="HA"):
    """Annual CER gain (pp, vs the HA strategy) for a grid of transaction costs (basis points)."""
    rows = {}
    for bp in costs_bp:
        e = economic_table(fc, models, ret, rf, var_hat, gamma=gamma, cost=bp / 1e4, bench=bench)
        rows[bp] = e["CER_gain_net"]
    return pd.DataFrame(rows)


def scenario_table(fc, models, panel_eq_prem, ret, rf, bench="HA", cost=0.0, levels=False):
    """
    CER gains (vs the HA strategy) under alternative investor specifications, after proportional
    transaction costs `cost` (0 = before costs). levels=True returns CER levels instead of gains,
    including passive buy-and-hold of the S&P 500 (which needs no forecast and has no turnover).
    """
    idx = ret.index
    v60 = variance_forecast(panel_eq_prem, idx)
    vew = variance_forecast_ewma(panel_eq_prem, idx)
    specs = {
        "base (g=3, 60m var, max 150%)": dict(var_hat=v60, gamma=3.0, bounds=(0.0, 1.5)),
        "max weight 100%": dict(var_hat=v60, gamma=3.0, bounds=(0.0, 1.0)),
        "g=2": dict(var_hat=v60, gamma=2.0, bounds=(0.0, 1.5)),
        "g=5": dict(var_hat=v60, gamma=5.0, bounds=(0.0, 1.5)),
        "EWMA variance": dict(var_hat=vew, gamma=3.0, bounds=(0.0, 1.5)),
    }
    out = {}
    for name, sp in specs.items():
        def stat(m):
            w = portfolio_weights(fc[m], sp["var_hat"], sp["gamma"], sp["bounds"])
            return portfolio_stats(w, ret, rf, sp["gamma"], cost)["CER"]
        if levels:
            r = np.asarray(ret)
            col = {m: stat(m) for m in [bench] + list(models)}
            col["Buy & hold S&P 500"] = 100 * 12 * (r.mean() - 0.5 * sp["gamma"] * r.var(ddof=1))
            out[name] = pd.Series(col)
        else:
            base = stat(bench)
            out[name] = pd.Series({m: stat(m) - base for m in models})
    return pd.DataFrame(out)


def breakeven_cost(fc, models, ret, rf, var_hat, gamma=config.RISK_AVERSION, bench="HA", hi_bp=200.0):
    """
    Transaction cost (basis points per unit of turnover) at which a model's CER gain over the
    historical-average strategy falls to zero (bisection). 0 = no gain even without costs;
    NaN = still positive at `hi_bp`.
    """
    def gain(m, c):
        w = portfolio_weights(fc[m], var_hat, gamma)
        wb = portfolio_weights(fc[bench], var_hat, gamma)
        return (portfolio_stats(w, ret, rf, gamma, c / 1e4)["CER"]
                - portfolio_stats(wb, ret, rf, gamma, c / 1e4)["CER"])
    out = {}
    for m in models:
        if gain(m, 0.0) <= 0:
            out[m] = 0.0
        elif gain(m, hi_bp) > 0:
            out[m] = np.nan
        else:
            lo, hi = 0.0, hi_bp
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if gain(m, mid) > 0 else (lo, mid)
            out[m] = 0.5 * (lo + hi)
    return pd.Series(out, name="breakeven_bp")


def sharpe_diff_test(rp_a, rp_b, rf, block=6, n_boot=5000, seed=config.RANDOM_SEED):
    """
    Test H0: Sharpe(a) = Sharpe(b) for two return series (excess of `rf`), two-sided p-value.
    Paired circular block bootstrap (block length `block` months, centred statistic), in the
    spirit of Ledoit & Wolf (2008) but WITHOUT their studentisation; treat as approximate.
    Returns (annualized Sharpe difference, p-value).
    """
    ea = np.asarray(rp_a) - np.asarray(rf)
    eb = np.asarray(rp_b) - np.asarray(rf)
    n = len(ea)
    sr = lambda x: np.sqrt(12) * x.mean(axis=-1) / x.std(axis=-1, ddof=1)
    d = float(sr(ea) - sr(eb))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    d_star = sr(ea[idx]) - sr(eb[idx])
    p = float(np.mean(np.abs(d_star - d) >= abs(d)))
    return d, p


def cer_diff_test(rp_a, rp_b, gamma=config.RISK_AVERSION, block=6, n_boot=5000, seed=config.RANDOM_SEED):
    """
    Test H0: CER(a) = CER(b) for two monthly portfolio-return series (paired circular block
    bootstrap, centred statistic, two-sided). Returns (annualized CER difference in %, p-value).
    """
    a, b = np.asarray(rp_a), np.asarray(rp_b)
    n = len(a)
    cer = lambda x: 1200 * (x.mean(axis=-1) - 0.5 * gamma * x.var(axis=-1, ddof=1))
    d = float(cer(a) - cer(b))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    d_star = cer(a[idx]) - cer(b[idx])
    return d, float(np.mean(np.abs(d_star - d) >= abs(d)))
