"""
plotting.py
-----------
All figures of the project. Every function saves a PNG to figures/ and returns
the matplotlib Figure so it can also be shown inside the notebook.

Design rules used throughout:
    * one color-blind-safe categorical palette, assigned in a fixed order
    * diverging blue/red with a grey midpoint for signed numbers (R^2_OS, coefficients)
    * light grey bands for NBER recessions
    * thin lines, light grid, no chart junk, one y-axis per panel
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from . import config

# --------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = PALETTE
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#9c9c9c"
REC_SHADE = "#ececec"

DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#ec4647", "#f4a3a3", "#efefef", "#9dc8f7", "#1757ac"])

mpl.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "axes.labelcolor": INK_2, "axes.edgecolor": "#bdbdbd",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "legend.frameon": False, "legend.fontsize": 8.5,
    "lines.linewidth": 1.4,
    "axes.xmargin": 0.02, "axes.ymargin": 0.10,
})


def _save(fig, name):
    fig.savefig(config.FIGURES / f"{name}.png", facecolor="white")
    return fig


def shade_recessions(ax, start=None, end=None):
    """Grey bands for NBER recessions inside the visible date range."""
    for peak, trough in config.NBER_RECESSIONS:
        a = pd.Timestamp(peak) + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(1)
        b = pd.Timestamp(trough) + pd.offsets.MonthEnd(0)
        if (start is not None and b < start) or (end is not None and a > end):
            continue
        ax.axvspan(a, b, color=REC_SHADE, lw=0, zorder=0)


def _label(m):
    return config.MODEL_LABELS.get(m, m)


def _pct(ax, axis="y", decimals=0):
    fmt = mpl.ticker.PercentFormatter(xmax=1, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# --------------------------------------------------------------------------
# 1. Data description
# --------------------------------------------------------------------------
def plot_equity_premium(panel):
    y = panel["eq_prem"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    shade_recessions(ax)
    ax.plot(y.index, y.rolling(12).mean() * 12, color=NEUTRAL, lw=0.7, label="1-year rolling mean (annualized)")
    ax.plot(y.index, y.rolling(120).mean() * 12, color=BLUE, lw=2,
            label="10-year rolling mean (annualized)")
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.axvline(pd.Timestamp(config.OOS_START), color=INK, lw=1, ls="--")
    ax.text(pd.Timestamp(config.OOS_START), ax.get_ylim()[1] * 0.92, "  out-of-sample period starts",
            color=INK_2, fontsize=8, va="top")
    _pct(ax)
    ax.set_title("US equity premium (S&P 500 minus T-bill), 1927-2023")
    ax.legend(loc="lower right", ncol=2)
    ax.set_xlim(y.index[0], y.index[-1])
    ax.text(0, -0.13, "Grey bands: NBER recessions.", transform=ax.transAxes, color=INK_2, fontsize=8)
    return _save(fig, "fig01_equity_premium")


def plot_predictors(panel):
    preds = config.EXTENDED_PREDICTORS
    ncols, nrows = 4, int(np.ceil(len(preds) / 4))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 2.0 * nrows), sharex=True)
    for ax, v in zip(axes.flat, preds):
        shade_recessions(ax)
        color = BLUE if v in config.CLASSIC_PREDICTORS else ORANGE
        ax.plot(panel.index, panel[v], color=color, lw=0.9)
        ax.set_title(config.PREDICTOR_LABELS[v] + f" ({v})", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.xaxis.set_major_locator(mpl.dates.YearLocator(20))
        ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
    for ax in axes.flat[len(preds):]:
        ax.set_visible(False)
    handles = [mpl.lines.Line2D([], [], color=BLUE, label="Classic Welch-Goyal (2008) predictors"),
               mpl.lines.Line2D([], [], color=ORANGE, label="Newer predictors (Goyal, Welch & Zafirov, 2024)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("The 22 predictor variables, 1927-2023", x=0.01, ha="left", y=1.04,
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    return _save(fig, "fig02_predictors")


def plot_correlation(panel):
    preds = config.EXTENDED_PREDICTORS
    corr = panel[preds].corr()
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(preds)), preds, rotation=90)
    ax.set_yticks(range(len(preds)), preds)
    ax.grid(False)
    for i in range(len(preds)):
        for j in range(len(preds)):
            if abs(corr.iloc[i, j]) >= 0.5 and i != j:
                ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(corr.iloc[i, j]) > 0.75 else INK)
    ax.axhline(len(config.CLASSIC_PREDICTORS) - 0.5, color=INK, lw=0.8)
    ax.axvline(len(config.CLASSIC_PREDICTORS) - 0.5, color=INK, lw=0.8)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Correlation")
    ax.set_title("Correlation between predictors (|r| >= 0.5 labelled)")
    return _save(fig, "fig03_correlation")


# --------------------------------------------------------------------------
# 2. Replication of Welch & Goyal (2008): univariate predictors
# --------------------------------------------------------------------------
def plot_is_vs_oos(uni_table):
    """Dumbbell: full-sample in-sample R^2 vs out-of-sample R^2 for each predictor."""
    t = uni_table.sort_values("R2_OS")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ypos = np.arange(len(t))
    ax.hlines(ypos, t["R2_OS"], t["R2_IS"], color="#c8c8c8", lw=1.5, zorder=1)
    ax.scatter(t["R2_IS"], ypos, color=BLUE, s=40, zorder=3, label="In-sample R² (full sample, 1927-2023)")
    ax.scatter(t["R2_OS"], ypos, color=ORANGE, s=40, zorder=3, label="Out-of-sample R² (1957-2023)")
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(ypos, [f"{config.PREDICTOR_LABELS[v]} ({v})" for v in t.index])
    ax.set_xlabel("R² in %")
    ax.legend(loc="upper left")
    ax.set_title("Univariate predictive regressions: good in-sample fit rarely survives out of sample")
    return _save(fig, "fig04_is_vs_oos_univariate")


def plot_cdsfe_grid(y, fc, models, name, title, bench="HA", labeler=None, color=BLUE, ncols=4):
    from .evaluation import cdsfe
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 2.3 * nrows), sharex=True, sharey=True)
    for ax, m in zip(np.atleast_1d(axes).flat, models):
        shade_recessions(ax, y.index[0], y.index[-1])
        ax.plot(y.index, cdsfe(y, fc[m], fc[bench]), color=color, lw=1.2)
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_title(labeler(m) if labeler else _label(m), fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.set_xlim(y.index[0], y.index[-1])
    for ax in np.atleast_1d(axes).flat[len(models):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.text(0.01, -0.01, "Cumulative squared forecast error of the historical average minus that of the "
             "model. Rising = model beats the benchmark; falling = model loses. Grey: NBER recessions.",
             color=INK_2, fontsize=8)
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------
# 3. Model comparison
# --------------------------------------------------------------------------
def plot_r2_bars(tables: dict, models):
    """R^2_OS per model; one panel per predictor set. Color = sign (diverging)."""
    fig, axes = plt.subplots(1, len(tables), figsize=(11, 4.6), sharey=True)
    lo = min(t.loc[models, "R2_OS"].min() for t in tables.values())
    hi = max(t.loc[models, "R2_OS"].max() for t in tables.values())
    pad = 0.15 * (hi - lo)
    for ax, (set_name, t) in zip(np.atleast_1d(axes), tables.items()):
        vals = t.loc[models, "R2_OS"]
        ypos = np.arange(len(models))[::-1]
        colors = [BLUE if v > 0 else RED for v in vals]
        ax.barh(ypos, vals, color=colors, height=0.62)
        from .evaluation import stars
        for yp, v, p in zip(ypos, vals, t.loc[models, "CW_p"]):
            ax.text(v + (0.03 * (hi - lo) if v >= 0 else -0.03 * (hi - lo)), yp,
                    f"{v:.2f}{stars(p)}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_yticks(ypos, [_label(m) for m in models])
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel("Out-of-sample R² vs historical average (%)")
        ax.set_title(f"{set_name.capitalize()} predictor set")
        ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.06, "Stars: Clark-West (2007) one-sided test of equal predictive accuracy against the "
             "alternative that the model improves on the historical average; * 10%, ** 5%, *** 1%.\n"
             "The test adjusts for parameter-estimation noise, so it can reject even when R²_OS is "
             "negative. Out-of-sample period 1957-2023.", color=INK_2, fontsize=8)
    fig.tight_layout()
    return _save(fig, "fig06_r2oos_models")


def plot_cdsfe_two_sets(y, fcs: dict, models, bench="HA"):
    from .evaluation import cdsfe
    ncols = 3
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 2.5 * nrows), sharex=True, sharey=True)
    colors = [BLUE, ORANGE]
    for ax, m in zip(axes.flat, models):
        shade_recessions(ax, y.index[0], y.index[-1])
        for (set_name, fc), c in zip(fcs.items(), colors):
            ax.plot(y.index, cdsfe(y, fc[m], fc[bench]), color=c, lw=1.2, label=set_name.capitalize())
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_title(_label(m), fontsize=9)
        ax.set_xlim(y.index[0], y.index[-1])
        ax.tick_params(labelsize=7.5)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    handles = [mpl.lines.Line2D([], [], color=c, label=f"{s.capitalize()} predictors")
               for s, c in zip(fcs, colors)]
    fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02))
    fig.suptitle("Cumulative performance vs the historical average, 1957-2023", x=0.01, ha="left",
                 fontweight="bold", fontsize=11, y=1.01)
    fig.text(0.01, -0.01, "Cumulative difference in squared forecast errors (HA minus model). Rising = "
             "model better. Grey bands: NBER recessions.", color=INK_2, fontsize=8)
    fig.tight_layout()
    return _save(fig, "fig07_cdsfe_models")


def plot_business_cycle(table, models, set_name):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(models))
    w = 0.38
    exp_, rec_ = table.loc[models, "R2_OS_exp"], table.loc[models, "R2_OS_rec"]
    ax.bar(x - w / 2 - 0.01, exp_, w, color=BLUE, label="Expansions")
    ax.bar(x + w / 2 + 0.01, rec_, w, color=ORANGE, label="NBER recessions")
    ax.axhline(0, color=INK, lw=0.9)
    ax.set_xticks(x, [_label(m) for m in models], rotation=30, ha="right")
    ax.set_ylabel("Out-of-sample R² (%)")
    ax.legend(loc="lower left", ncol=2)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Out-of-sample R² in expansions and recessions ({set_name} predictors)")
    return _save(fig, "fig08_business_cycle")


def plot_forecasts(fc, models, bench="HA"):
    ncols = 3
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 2.4 * nrows), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, models):
        shade_recessions(ax, fc.index[0], fc.index[-1])
        ax.plot(fc.index, 12 * fc[m], color=BLUE, lw=0.9, label=_label(m))
        ax.plot(fc.index, 12 * fc[bench], color=INK, lw=1.4, label="Historical average")
        ax.axhline(0, color=INK_2, lw=0.6)
        ax.set_title(_label(m), fontsize=9)
        ax.set_xlim(fc.index[0], fc.index[-1])
        _pct(ax)
        ax.tick_params(labelsize=7.5)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    handles = [mpl.lines.Line2D([], [], color=BLUE, label="Model forecast"),
               mpl.lines.Line2D([], [], color=INK, lw=1.4, label="Historical average (benchmark)")]
    fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02))
    fig.suptitle("Monthly equity premium forecasts (annualized)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11, y=1.01)
    fig.tight_layout()
    return _save(fig, "fig09_forecasts")


def plot_rolling_r2(y, fc, models, bench="HA", window=120):
    from .evaluation import rolling_r2_oos
    fig, ax = plt.subplots(figsize=(10, 4))
    shade_recessions(ax, y.index[0], y.index[-1])
    for m, c in zip(models, PALETTE):
        r = rolling_r2_oos(y, fc[m], fc[bench], window)
        ax.plot(r.index, r, color=c, lw=1.6, label=_label(m))
    ax.axhline(0, color=INK, lw=0.9)
    _pct(ax)
    ax.set_xlim(y.index[0] + pd.DateOffset(months=window), y.index[-1])
    ax.margins(y=0.06)
    ax.legend(loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Rolling 10-year out-of-sample R² vs the historical average", pad=24)
    ax.text(0, -0.12, "Each point is the R²_OS over the previous 120 months.",
            transform=ax.transAxes, color=INK_2, fontsize=8)
    return _save(fig, "fig10_rolling_r2")


def plot_decade_heatmap(dec_table):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    vmax = np.nanpercentile(np.abs(dec_table.values), 95)
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    im = ax.imshow(dec_table.clip(-vmax, vmax), cmap=DIVERGING, norm=norm, aspect="auto")
    ax.set_xticks(range(dec_table.shape[1]), dec_table.columns)
    ax.set_yticks(range(dec_table.shape[0]), [_label(m) for m in dec_table.index])
    ax.grid(False)
    for i in range(dec_table.shape[0]):
        for j in range(dec_table.shape[1]):
            v = dec_table.iloc[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.7 * vmax else INK)
    fig.colorbar(im, ax=ax, label="R²_OS (%)", shrink=0.85)
    ax.set_title("Out-of-sample R² by decade (%), classic predictors")
    return _save(fig, "fig11_decade_heatmap")


# --------------------------------------------------------------------------
# 4. Inside the models
# --------------------------------------------------------------------------
def plot_lasso_coefs(coefs):
    c = coefs.T
    vmax = np.abs(c.values).max() or 1
    fig, ax = plt.subplots(figsize=(11, 5.5))
    im = ax.imshow(c, cmap=DIVERGING, norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax),
                   aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(c)), [f"{config.PREDICTOR_LABELS[v]} ({v})" for v in c.index])
    years = c.columns
    step = 5
    ax.set_xticks(range(0, len(years), step), years[::step])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Coefficient on standardized predictor", shrink=0.8)
    ax.set_title("Which predictors does the Lasso keep? Coefficients at each annual re-estimation")
    ax.text(0, -0.09, "Light grey = predictor dropped (coefficient exactly zero). Extended predictor set.",
            transform=ax.transAxes, color=INK_2, fontsize=8)
    return _save(fig, "fig12_lasso_coefficients")


def plot_importance(imp, models=("LASSO", "RF", "GBRT", "NN"), top=10):
    fig, axes = plt.subplots(1, len(models), figsize=(12, 4.2))
    for ax, m in zip(axes, models):
        # normalize within each re-estimation year first, then average (same as fig14)
        piv = imp[imp.model == m].pivot(index="year", columns="predictor", values="importance").clip(lower=0)
        piv = piv.div(piv.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        d = piv.mean().sort_values().tail(top)
        ax.barh(range(len(d)), d.values, color=BLUE, height=0.65)
        ax.set_yticks(range(len(d)), d.index)
        ax.set_title(_label(m), fontsize=9.5)
        _pct(ax, "x")
        ax.grid(axis="y", visible=False)
        ax.tick_params(labelsize=8)
    fig.suptitle("Variable importance (share of in-sample R² lost when a predictor is removed), "
                 "normalized within each year, then averaged", x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    return _save(fig, "fig13_variable_importance")


def plot_importance_time(imp, model="RF", top=8):
    d = imp[imp.model == model].pivot(index="year", columns="predictor", values="importance").clip(lower=0)
    d = d.div(d.sum(axis=1), axis=0)
    keep = d.mean().sort_values(ascending=False).head(top).index
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(d[keep].T, cmap=LinearSegmentedColormap.from_list("seq", ["#ffffff", "#9dc8f7", "#0e3d7e"]),
                   aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(keep)), keep)
    ax.set_xticks(range(0, len(d), 5), d.index[::5])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Share of importance", shrink=0.85)
    ax.set_title(f"{_label(model)}: how the importance of the top predictors changes over time")
    return _save(fig, "fig14_importance_over_time")


def plot_train_vs_test(train_r2, acc_table, models):
    """Average in-sample (training) R^2 vs out-of-sample R^2: a picture of overfitting."""
    is_ = train_r2[models].mean() * 100
    oos = acc_table.loc[models, "R2_OS"]
    order = is_.sort_values().index
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ypos = np.arange(len(order))
    ax.hlines(ypos, oos[order], is_[order], color="#c8c8c8", lw=1.5)
    ax.scatter(is_[order], ypos, color=BLUE, s=45, zorder=3, label="In-sample R² (avg. over estimation windows)")
    ax.scatter(oos[order], ypos, color=ORANGE, s=45, zorder=3, label="Out-of-sample R²")
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(ypos, [_label(m) for m in order])
    ax.set_xlabel("R² (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title("The gap between fitting the past and predicting the future")
    return _save(fig, "fig15_train_vs_test")


def plot_hyperparams(hp):
    panels = [("LASSO_alpha", "Lasso penalty (alpha)", True), ("RIDGE_alpha", "Ridge penalty (alpha)", True),
              ("PCR_k", "PCR: number of components", False), ("RF_max_depth", "Random forest: max depth", False),
              ("GBRT_n_rounds", "Boosting: number of trees", False), ("NN_alpha", "Neural net: L2 penalty", True)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharex=True)
    for ax, (col, title, log) in zip(axes.flat, panels):
        ax.step(hp.index, hp[col], where="post", color=BLUE, lw=1.6)
        if log:
            ax.set_yscale("log")
            lo_, hi_ = np.log10(hp[col].min()), np.log10(hp[col].max())
            pad_ = max(0.12 * (hi_ - lo_), 0.15)
            ax.set_ylim(10 ** (lo_ - pad_), 10 ** (hi_ + pad_))
        else:
            lo_, hi_ = hp[col].min(), hp[col].max()
            pad_ = max(0.12 * (hi_ - lo_), 0.3)
            ax.set_ylim(lo_ - pad_, hi_ + pad_)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7.5)
    fig.suptitle("Hyper-parameters chosen on the validation window at each annual re-estimation",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    return _save(fig, "fig16_hyperparameters")


# --------------------------------------------------------------------------
# 5. Economic value
# --------------------------------------------------------------------------
def plot_weights(fc, models, var_hat, set_name="classic"):
    from .evaluation import portfolio_weights
    fig, axes = plt.subplots(len(models), 1, figsize=(10, 1.7 * len(models)), sharex=True, sharey=True)
    for ax, m in zip(axes, models):
        shade_recessions(ax, fc.index[0], fc.index[-1])
        w = portfolio_weights(fc[m], var_hat)
        ax.fill_between(fc.index, 0, w, color=BLUE, alpha=0.35, lw=0, step="mid")
        ax.plot(fc.index, w, color=BLUE, lw=0.8, drawstyle="steps-mid")
        ax.set_ylim(0, 1.85)
        ax.yaxis.set_major_locator(mpl.ticker.FixedLocator([0, 0.5, 1.0, 1.5]))
        ax.set_xlim(fc.index[0], fc.index[-1])
        ax.text(0.005, 0.90, _label(m), transform=ax.transAxes, fontweight="bold", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.tick_params(labelsize=7.5)
        _pct(ax)
    fig.suptitle(f"Equity weight of a mean-variance investor ({set_name} predictors, risk aversion 3, weights 0-150%)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    return _save(fig, "fig17_portfolio_weights")


def plot_wealth(wealth, models, wealth_net=None, cost_bp=50):
    """Log wealth paths before (left) and after (right) transaction costs, incl. buy-and-hold."""
    panels = [("Before transaction costs", wealth)]
    if wealth_net is not None:
        panels.append((f"After {cost_bp} bp transaction costs", wealth_net))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 4.4), sharey=True, squeeze=False)
    for ax, (title, w) in zip(axes[0], panels):
        shade_recessions(ax, w.index[0], w.index[-1])
        cols = ["Buy & hold S&P 500"] + list(models)
        colors = [INK] + PALETTE[:len(models)]
        for c, col in zip(cols, colors):
            ax.plot(w.index, w[c], color=col, lw=1.8 if c != cols[0] else 1.2,
                    label=f"{_label(c)}: ${w[c].iloc[-1]:,.0f}")
        ax.plot(w.index, w["T-bills"], color=NEUTRAL, lw=1, ls="--",
                label=f"T-bills: ${w['T-bills'].iloc[-1]:,.0f}")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
        ax.set_xlim(w.index[0], w.index[-1])
        ax.legend(loc="upper left", title="Value in December 2023", title_fontsize=8, fontsize=7.5, alignment="left")
        ax.set_title(title)
    fig.suptitle("Growth of $1 invested in January 1957 (log scale), extended predictor set", x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    return _save(fig, "fig18_wealth")


def plot_economic_bars(econ, models):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    ypos = np.arange(len(models))[::-1]
    for ax, (col, title) in zip(axes, [("CER_gain", "Before transaction costs"),
                                       ("CER_gain_net", "After 50 bp transaction costs")]):
        v = econ.loc[models, col]
        ax.barh(ypos, v, color=[BLUE if x > 0 else RED for x in v], height=0.62)
        for yp, x in zip(ypos, v):
            ax.text(x + (0.04 if x >= 0 else -0.04), yp, f"{x:.2f}", va="center",
                    ha="left" if x >= 0 else "right", fontsize=8)
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_yticks(ypos, [_label(m) for m in models])
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Annual CER gain vs historical average (percentage points)")
        ax.grid(axis="y", visible=False)
        lim = max(abs(econ.loc[models, ["CER_gain", "CER_gain_net"]].values).max() * 1.35, 0.5)
        ax.set_xlim(-lim, lim)
    fig.suptitle("Economic value: certainty-equivalent return gain for a mean-variance investor (γ = 3)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    return _save(fig, "fig19_cer_gains")


def plot_drawdowns(wealth, models):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    shade_recessions(ax, wealth.index[0], wealth.index[-1])
    cols = ["Buy & hold S&P 500"] + list(models)
    colors = [INK] + PALETTE[:len(models)]
    for c, col in zip(cols, colors):
        dd = wealth[c] / wealth[c].cummax() - 1
        ax.plot(dd.index, dd, color=col, lw=1.0 if c == cols[0] else 1.4, label=_label(c))
    ax.set_ylim(top=0.04)
    _pct(ax)
    ax.set_xlim(wealth.index[0], wealth.index[-1])
    ax.legend(loc="lower center", ncol=len(cols), bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Drawdowns: loss from the previous peak", pad=24)
    return _save(fig, "fig20_drawdowns")


# --------------------------------------------------------------------------
# 6. Additions: data audit and transaction-cost sensitivity
# --------------------------------------------------------------------------
def plot_data_audit(x_raw):
    """Share of months with an exactly-zero value, by decade and predictor (grey = no data)."""
    preds = config.EXTENDED_PREDICTORS
    x = x_raw[preds].loc["1920-01-01":"2023-12-31"]
    dec = x.index.year // 10 * 10
    z = x.eq(0).groupby(dec).mean().where(x.notna().groupby(dec).mean() > 0).T * 100
    fig, ax = plt.subplots(figsize=(9.5, 6))
    cmap = LinearSegmentedColormap.from_list("zeros", ["#ffffff", "#9dc8f7", "#0e3d7e"]).copy()
    cmap.set_bad("#d9d9d9")
    im = ax.imshow(np.ma.masked_invalid(z.values), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(z.shape[1]), [f"{d}s" for d in z.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(preds)), [f"{config.PREDICTOR_LABELS[v]} ({v})" for v in preds])
    ax.grid(False)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            v = z.iloc[i, j]
            if np.isfinite(v) and v >= 1:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 55 else INK)
    fig.colorbar(im, ax=ax, label="Months with value exactly 0 (%)", shrink=0.8)
    ax.set_title("Data audit: share of exactly-zero months by decade, 1920s-2020s")
    ax.text(0, -0.16, "Grey: no data in the raw file for that decade (the modeling sample starts in 1927, when all "
            "predictors are available).\nOil price changes (wtexas) are zero in about 40% of months, mostly before the "
            "1980s when prices were administered.", transform=ax.transAxes, color=INK_2, fontsize=8, va="top")
    return _save(fig, "fig21_data_audit")


def plot_cost_sensitivity(cs_classic, cs_extended, be_classic=None, be_extended=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    show = ["COMB", "OLS", "LASSO", "PCR", "RF", "GBRT", "NN", "ENS"]
    for ax, (name, cs) in zip(axes, [("Classic predictors", cs_classic), ("Extended predictors", cs_extended)]):
        for m, c in zip(show, [BLUE, NEUTRAL, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET, RED]):
            ax.plot(cs.columns, cs.loc[m], marker="o", ms=4, lw=1.6 if m in ("COMB", "NN") else 1.0,
                    color=c, label=_label(m))
        ax.axhline(0, color=INK, lw=0.9)
        ax.axvspan(2, 10, color="#dbe9fb", lw=0, zorder=0)       # realistic modern ETF/futures costs
        be = be_classic if name.startswith("Classic") else be_extended
        if be is not None:
            for m, c in zip(show, [BLUE, NEUTRAL, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET, RED]):
                if m in ("NN", "ENS", "COMB") and np.isfinite(be[m]) and 0 < be[m] <= cs.columns.max():
                    ax.plot([be[m]], [0], marker="D", ms=7, color=c, mec="white", zorder=5)
        ax.set_xlabel("Transaction cost (basis points per unit of turnover)")
        ax.set_title(name, fontsize=9.5)
    axes[0].set_ylabel("Annual CER gain vs historical average (pp)")
    lo = min(cs_classic.loc[show].values.min(), cs_extended.loc[show].values.min())
    hi = max(cs_classic.loc[show].values.max(), cs_extended.loc[show].values.max())
    pad = 0.08 * (hi - lo)
    axes[0].set_ylim(lo - pad, hi + pad)
    axes[1].legend(loc="lower left", ncol=2, fontsize=7.5)
    fig.suptitle("Net CER gain as a function of transaction costs", x=0.01, ha="left",
                 fontweight="bold", fontsize=10.5)
    fig.text(0.01, -0.03, "Blue band: 2-10 bp, typical modern index-futures/ETF costs. Diamonds: break-even cost of COMB, NN, ENS.", color=INK_2, fontsize=8)
    fig.tight_layout()
    return _save(fig, "fig22_cost_sensitivity")


# --------------------------------------------------------------------------
# 7. Additions after the second review: EDA, forecast distribution, risk-return
# --------------------------------------------------------------------------
def plot_eda_persistence(eda):
    """Lag-1 autocorrelation and excess kurtosis of the equity premium and the 22 predictors."""
    d = eda.drop(index="eq_prem", errors="ignore").sort_values("rho1")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    y = np.arange(len(d))
    axes[0].barh(y, d["rho1"], color=BLUE, height=0.65)
    axes[0].axvline(eda.loc["eq_prem", "rho1"], color=ORANGE, lw=1.4, ls="--")
    axes[0].text(eda.loc["eq_prem", "rho1"] + 0.02, 0.2, "equity premium", color=ORANGE, fontsize=8)
    axes[0].set_xlim(-0.2, 1.05)
    axes[0].set_title("Lag-1 autocorrelation (monthly)")
    axes[1].barh(y, d["kurtosis"], color=VIOLET, height=0.65)
    axes[1].axvline(eda.loc["eq_prem", "kurtosis"], color=ORANGE, lw=1.4, ls="--")
    axes[1].set_xlim(min(0, d["kurtosis"].min()) - 1, d["kurtosis"].max() * 1.08)
    axes[1].set_title("Excess kurtosis")
    axes[0].set_yticks(y, d.index)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.suptitle("Persistent predictors and fat tails: why Stambaugh bias and robust losses matter",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    return _save(fig, "fig23_eda_persistence")


def plot_forecast_distribution(fc, models):
    """Box plots of the annualized out-of-sample forecasts of each model (HA shown as a reference)."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    data = [fc[m] * 12 for m in models]
    bp = ax.boxplot(data, whis=(1, 99), showfliers=False, patch_artist=True, widths=0.6)
    for b in bp["boxes"]:
        b.set(facecolor="#dbe9fb", edgecolor=BLUE)
    for med in bp["medians"]:
        med.set(color=INK, lw=1.5)
    ax.set_xticks(range(1, len(models) + 1), [_label(m).replace(" (XGBoost)", "") for m in models], rotation=25, ha="right")
    ax.axhline(fc["HA"].mean() * 12, color=ORANGE, lw=1.2, ls="--")
    ax.text(len(models) + 0.45, fc["HA"].mean() * 12, "mean HA\nforecast", color=ORANGE, fontsize=8, va="center")
    ax.axhline(0, color=INK, lw=0.8)
    _pct(ax, decimals=0)
    ax.set_title("Out-of-sample forecasts, annualized: box = quartiles, whiskers = 1st-99th percentile")
    fig.tight_layout()
    return _save(fig, "fig24_forecast_distribution")


def plot_risk_return(points):
    """points: DataFrame index=strategy, columns ret (annual %), vol (annual %), turnover (% per month)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"Buy & hold S&P 500": INK}
    offsets = {"HA": (-8, 8), "COMB": (-6, -16), "NN": (8, -4), "ENS": (8, -14), "Buy & hold S&P 500": (8, 6)}
    for i, (name, r) in enumerate(points.iterrows()):
        c = colors.get(name, PALETTE[i % len(PALETTE)])
        ax.scatter(r["vol"], r["ret"], s=40 + 12 * r["turnover"], color=c, alpha=0.85, edgecolor="white", zorder=3)
        dx, dy = offsets.get(name, (6, 5))
        ax.annotate(_label(name), (r["vol"], r["ret"]), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                    ha="right" if dx < 0 else "left")
    ax.set_xlabel("Annualized volatility of the strategy return (%)")
    ax.set_ylabel("Annualized mean return (%)")
    ax.set_title("Risk and return of the strategies, extended predictors (marker size = monthly turnover)")
    ax.margins(0.18)
    fig.tight_layout()
    return _save(fig, "fig25_risk_return")
