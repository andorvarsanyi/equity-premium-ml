"""
Generates the LaTeX tables of the paper directly from results/tables/*.csv,
so every number in the paper comes from the code (no manual copying).

    python paper/make_tables.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

T = ROOT / "results" / "tables"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(exist_ok=True)
MODELS = ["OLS", "COMB", "RIDGE", "LASSO", "ENET", "PCR", "PLS", "RF", "GBRT", "NN", "ENS"]


def stars(p):
    return "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""


def num(x, d=2):
    if round(abs(x), d) == 0:
        x = 0.0
    return f"${x:.{d}f}$" if x >= 0 else f"$-{abs(x):.{d}f}$"


def num_star(x, p, d=2):
    s = f"{abs(x):.{d}f}{stars(p)}"
    return f"${s}$" if x >= 0 else f"$-{s}$"


def write(name, body):
    (OUT / f"{name}.tex").write_text(body)


# ---------------------------------------------------------------- Table 1
desc = pd.read_csv(T / "descriptive_stats.csv", index_col=0)
rows = []
for v in desc.index:
    label = "Equity premium" if v == "eq_prem" else config.PREDICTOR_LABELS[v]
    code = "" if v == "eq_prem" else f"\\texttt{{{v}}}"
    group = "" if v == "eq_prem" else ("Classic" if v in config.CLASSIC_PREDICTORS else "New")
    r = desc.loc[v]
    rows.append(f"{label} & {code} & {group} & {num(r['mean'], 4)} & {num(r['std'], 4)} & "
                f"{num(r['skew'], 1)} & {num(r['kurtosis'], 1)} & {num(r['rho1'], 2)} & {r['ADF_p']:.2f} \\\\")
    if v == "eq_prem" or v == "infl":
        rows.append("\\addlinespace")
write("tab_descriptive", "\n".join([
    "\\begin{tabular}{llcrrrrrr}", "\\toprule",
    "Variable & Code & Set & Mean & Std.\\ dev. & Skew. & Ex.\\ kurt. & $\\rho_1$ & ADF $p$ \\\\", "\\midrule", *rows,
    "\\bottomrule", "\\end{tabular}"]))

# ---------------------------------------------------------------- Table 2
uni = pd.read_csv(T / "univariate.csv", index_col=0)
rows = []
for v in uni.index:
    r = uni.loc[v]
    rows.append(f"{config.PREDICTOR_LABELS[v]} (\\texttt{{{v}}}) & {num(r['R2_IS'])} & {num(r['t_IS'])} & {num(r['t_IS_HAC'])} & "
                f"{num_star(r['R2_OS'], r['CW_p'])} & {r['CW_p']:.2f} \\\\")
    if v == "infl":
        rows.append("\\addlinespace")
write("tab_univariate", "\n".join([
    "\\begin{tabular}{lrrrrr}", "\\toprule",
    " & \\multicolumn{3}{c}{In sample (1927--2023)} & \\multicolumn{2}{c}{Out of sample (1957--2023)} \\\\",
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
    "Predictor & $R^2$ (\\%) & $t$ & $t_{HAC}$ & $R^2_{OS}$ (\\%) & CW $p$ \\\\", "\\midrule", *rows,
    "\\bottomrule", "\\end{tabular}"]))

# ---------------------------------------------------------------- Table 3 & 4
main = {s: pd.read_csv(T / f"main_results_{s}.csv", index_col=0) for s in ("classic", "extended")}
rows = []
for m in MODELS:
    cells = [config.MODEL_LABELS[m]]
    for s in ("classic", "extended"):
        r = main[s].loc[m]
        cells += [num_star(r["R2_OS"], r["CW_p"]), num(r["R2_OS_exp"]), num(r["R2_OS_rec"])]
    rows.append(" & ".join(cells) + " \\\\")
write("tab_accuracy", "\n".join([
    "\\begin{tabular}{lrrrrrr}", "\\toprule",
    " & \\multicolumn{3}{c}{Classic predictors (14)} & \\multicolumn{3}{c}{Extended predictors (22)} \\\\",
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
    "Model & $R^2_{OS}$ & Expansion & Recession & $R^2_{OS}$ & Expansion & Recession \\\\", "\\midrule",
    *rows, "\\bottomrule", "\\end{tabular}"]))

bh = pd.read_csv(T / "buy_and_hold.csv", index_col=0).iloc[:, 0]
rows = []
for m in MODELS + ["HA"]:
    cells = [config.MODEL_LABELS[m] + (" (benchmark)" if m == "HA" else "")]
    for s in ("classic", "extended"):
        r = main[s].loc[m]
        if m == "HA":
            cells += [f"[{r['CER']:.2f}]", "--", f"{r['Sharpe']:.2f}", f"{r['turnover']:.1f}", num(r["max_drawdown"], 1)]
        else:
            cells += [num(r["CER_gain"]), num(r["CER_gain_net"]), f"{r['Sharpe']:.2f}",
                      f"{r['turnover']:.1f}", num(r["max_drawdown"], 1)]
    if m == "HA":
        rows.append("\\addlinespace")
    rows.append(" & ".join(cells) + " \\\\")
rows.append(f"Buy-and-hold S\\&P 500 & [{bh['CER']:.2f}] & -- & {bh['Sharpe']:.2f} & 0.0 & "
            f"{num(bh['max_drawdown'], 1)} & & & & & \\\\")
write("tab_economic", "\n".join([
    "\\begin{tabular}{lrrrrrrrrrr}", "\\toprule",
    " & \\multicolumn{5}{c}{Classic predictors} & \\multicolumn{5}{c}{Extended predictors} \\\\",
    "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
    "Model & $\\Delta$CER & $\\Delta$CER$_{net}$ & SR & TO & MDD & $\\Delta$CER & $\\Delta$CER$_{net}$ & SR & TO & MDD \\\\",
    "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]))

# ---------------------------------------------------------------- Inference table
rows = []
for m in MODELS:
    cells = [config.MODEL_LABELS[m]]
    for s_ in ("classic", "extended"):
        r = main[s_].loc[m]
        cells += [f"{r['CW_p']:.3f}", f"{r['CW_p_HAC']:.3f}", f"{r['CW_p_Holm']:.3f}", f"{r['CW_p_HAC_Holm']:.3f}"]
    rows.append(" & ".join(cells) + " \\\\")
write("tab_inference", "\n".join([
    "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
    " & \\multicolumn{4}{c}{Classic predictors} & \\multicolumn{4}{c}{Extended predictors} \\\\",
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
    "Model & CW $p$ & HAC $p$ & Holm & Holm-HAC & CW $p$ & HAC $p$ & Holm & Holm-HAC \\\\", "\\midrule", *rows,
    "\\bottomrule", "\\end{tabular}"]))

# ---------------------------------------------------------------- Robustness table
rob = pd.read_csv(T / "robustness.csv", index_col=[0, 1])
cols = [("R2_OS_CT", "CT"), ("R2_OS_1965_2023", "1965--2023"), ("R2_OS_1965_2021", "1965--2021"),
        ("R2_OS_1990", "From 1990"), ("R2_OS_2000", "From 2000")]
rows = []
for m in MODELS:
    cells = [config.MODEL_LABELS[m]]
    for s_ in ("classic", "extended"):
        cells += [num(rob.loc[(s_, m), c]) for c, _ in cols]
    rows.append(" & ".join(cells) + " \\\\")
hdr = " & ".join(l for _, l in cols)
write("tab_robustness", "\n".join([
    "\\begin{tabular}{lrrrrrrrrrr}", "\\toprule",
    " & \\multicolumn{5}{c}{Classic predictors} & \\multicolumn{5}{c}{Extended predictors} \\\\",
    "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
    f"Model & {hdr} & {hdr} \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]))

# ---------------------------------------------------------------- Transaction-cost table
cs = {s_: pd.read_csv(T / f"cost_sensitivity_{s_}.csv", index_col=0) for s_ in ("classic", "extended")}
bps = list(cs["classic"].columns)
rows = []
for m in MODELS:
    cells = [config.MODEL_LABELS[m]]
    for s_ in ("classic", "extended"):
        cells += [num(cs[s_].loc[m, b]) for b in bps]
    rows.append(" & ".join(cells) + " \\\\")
hdr = " & ".join(str(b) for b in bps)
write("tab_costs", "\n".join([
    "\\begin{tabular}{l" + "r" * (2 * len(bps)) + "}", "\\toprule",
    f" & \\multicolumn{{{len(bps)}}}{{c}}{{Classic predictors}} & \\multicolumn{{{len(bps)}}}{{c}}{{Extended predictors}} \\\\",
    f"\\cmidrule(lr){{2-{1 + len(bps)}}}\\cmidrule(lr){{{2 + len(bps)}-{1 + 2 * len(bps)}}}",
    f"Model & {hdr} & {hdr} \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]))

# ---------------------------------------------------------------- Investor scenarios (gross, net, levels)
names = ["Base", "Cap 100\\%", "$\\gamma{=}2$", "$\\gamma{=}5$", "EWMA var."]
hdr = " & ".join(names)
for kind, fname in (("gross", "investor_scenarios_{}.csv"), ("net", "investor_scenarios_net_{}.csv")):
    sc = {s_: pd.read_csv(T / fname.format(s_), index_col=0) for s_ in ("classic", "extended")}
    rows = []
    for mm in MODELS:
        cells = [config.MODEL_LABELS[mm]]
        for s_ in ("classic", "extended"):
            cells += [num(sc[s_].loc[mm, c]) for c in sc[s_].columns]
        rows.append(" & ".join(cells) + " \\\\")
    write("tab_scenarios" if kind == "gross" else "tab_scenarios_net", "\n".join([
        "\\begin{tabular}{lrrrrrrrrrr}", "\\toprule",
        " & \\multicolumn{5}{c}{Classic predictors} & \\multicolumn{5}{c}{Extended predictors} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
        f"Model & {hdr} & {hdr} \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]))
lv = {s_: pd.read_csv(T / f"investor_scenarios_levels_{s_}.csv", index_col=0) for s_ in ("classic", "extended")}
rows = []
for s_ in ("classic", "extended"):
    for nm in lv[s_].index:
        if s_ == "extended" and nm in ("HA", "Buy & hold S&P 500"):
            continue
        lab = nm.replace("&", "\\&") if nm == "Buy & hold S&P 500" else config.MODEL_LABELS[nm]
        lab = lab if nm in ("HA", "Buy & hold S&P 500") else f"{lab} ({s_})"
        rows.append(lab + " & " + " & ".join(f"{v:.2f}" for v in lv[s_].loc[nm]) + " \\\\")
write("tab_scenario_levels", "\n".join([
    "\\begin{tabular}{lrrrrr}", "\\toprule", f"Strategy & {hdr} \\\\", "\\midrule", *rows,
    "\\bottomrule", "\\end{tabular}"]))

# ---------------------------------------------------------------- Sub-sample economic value
sub_ = pd.read_csv(T / "economics_subsample.csv", index_col=0, header=[0, 1, 2])
periods = ["from 1957", "from 1990", "from 2000"]
rows = []
for mm in MODELS:
    cells = [config.MODEL_LABELS[mm]]
    for s_ in ("classic", "extended"):
        for per in periods:
            cells.append(f"{num(sub_.loc[mm, (s_, per, 'CER_gain')])} / {num(sub_.loc[mm, (s_, per, 'CER_gain_net')])}")
    rows.append(" & ".join(cells) + " \\\\")
write("tab_subsample_econ", "\n".join([
    "\\begin{tabular}{lrrrrrr}", "\\toprule",
    " & \\multicolumn{3}{c}{Classic predictors} & \\multicolumn{3}{c}{Extended predictors} \\\\",
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
    "Model & 1957--2023 & 1990--2023 & 2000--2023 & 1957--2023 & 1990--2023 & 2000--2023 \\\\", "\\midrule", *rows,
    "\\bottomrule", "\\end{tabular}"]))

# ---------------------------------------------------------------- Strategy comparison (incl. buy-and-hold)
sc2 = pd.read_csv(T / "strategy_comparison.csv", index_col=0)
be = pd.read_csv(T / "breakeven_costs.csv", index_col=0)
rows = []
for name, r in sc2.iterrows():
    nm = name.replace("&", "\\&").replace("%", "\\%")
    rows.append(f"{nm} & {r['CER']:.2f} & {r['Sharpe']:.2f} & {num(r['max_drawdown'], 1)} & {r['turnover']:.1f} & "
                f"{r['avg_weight']:.2f} & {r['ann_return']:.1f} & {r['ann_vol']:.1f} \\\\")
write("tab_strategies", "\n".join([
    "\\begin{tabular}{lrrrrrrr}", "\\toprule",
    "Strategy & CER & SR & MDD & TO & Avg.\\ weight & Mean ret. & Vol. \\\\", "\\midrule", *rows,
    "\\bottomrule", "\\end{tabular}"]))

rows = []
for mname in MODELS:
    cells = [config.MODEL_LABELS[mname]]
    for s_ in ("classic", "extended"):
        v = be.loc[mname, s_]
        cells.append("$>200$" if pd.isna(v) else ("none" if v == 0 else f"{v:.1f}"))
        cells.append(f"{main[s_].loc[mname, 'Sharpe']:.2f}")
        cells.append("--" if pd.isna(main[s_].loc[mname, 'Sharpe_diff_p']) else f"{main[s_].loc[mname, 'Sharpe_diff_p']:.2f}")
        cells.append(f"{main[s_].loc[mname, 'CER_gain_p']:.2f}")
        cells.append(f"{main[s_].loc[mname, 'CER_gain_net_p']:.2f}")
    rows.append(" & ".join(cells) + " \\\\")
write("tab_breakeven", "\n".join([
    "\\begin{tabular}{lrrrrrrrrrr}", "\\toprule",
    " & \\multicolumn{5}{c}{Classic predictors} & \\multicolumn{5}{c}{Extended predictors} \\\\",
    "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
    "Model & BE (bp) & SR & SR $p$ & $\\Delta$CER $p$ & net $p$ & BE (bp) & SR & SR $p$ & $\\Delta$CER $p$ & net $p$ \\\\", "\\midrule", *rows,
    "\\bottomrule", "\\end{tabular}"]))

# ---------------------------------------------------------------- Rolling 30-year window, all models
rw = pd.read_csv(T / "rolling_window.csv", index_col=[0, 1])
rows = []
for mm in ["HA"] + MODELS:
    cells = [config.MODEL_LABELS[mm]]
    for s_ in ("classic", "extended"):
        r = rw.loc[(s_, mm)]
        cp = "--" if pd.isna(r["CW_p_vs_rolling_HA"]) else f"{r['CW_p_vs_rolling_HA']:.2f}"
        cells += [num(r["R2_OS_expanding_model"]), num(r["R2_OS_vs_expanding_HA"]), num(r["R2_OS_vs_rolling_HA"]), cp]
    rows.append(" & ".join(cells) + " \\\\")
write("tab_rolling", "\n".join([
    "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
    " & \\multicolumn{4}{c}{Classic predictors} & \\multicolumn{4}{c}{Extended predictors} \\\\",
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
    "Model & Expanding & Rolling & vs.\\ rolling HA & CW $p$ & Expanding & Rolling & vs.\\ rolling HA & CW $p$ \\\\",
    "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]))

# ---------------------------------------------------------------- Hyper-parameter grids and saturation
from src import models as M_  # noqa: E402
GRID_VALUES = {"RIDGE_alpha": M_.RIDGE_ALPHAS, "LASSO_alpha": M_.LASSO_ALPHAS, "ENET_alpha": M_.ENET_ALPHAS,
               "ENET_l1": M_.ENET_L1, "PCR_k": M_.PCR_COMPONENTS, "PLS_k": M_.PLS_COMPONENTS, "RF_max_depth": M_.RF_GRID["max_depth"],
               "RF_max_features": M_.RF_GRID["max_features"], "GBRT_max_depth": M_.GBRT_DEPTHS,
               "GBRT_n_rounds": M_.GBRT_ROUNDS, "NN_alpha": M_.NN_ALPHAS}
hp = {s_: pd.read_csv(T / f"hyperparams_{s_}.csv", index_col=0) for s_ in ("classic", "extended")}
grid = [("RIDGE_alpha", "Ridge penalty", "$10^{-1}$ to $10^{7}$ (33 values, log scale)", "max"),
        ("LASSO_alpha", "Lasso penalty", "$10^{-5}$ to $10^{-1.5}$ (25 values)", "max"),
        ("ENET_alpha", "Elastic-net penalty", "$10^{-5}$ to $10^{0}$ (26 values)", "max"),
        ("ENET_l1", "Elastic-net $L_1$ share", "0.1, 0.5", "min"),
        ("PCR_k", "PCR components", "1, 2, 3, 4, 5", "min"),
        ("PLS_k", "PLS components", "1, 2, 3, 4, 5", "min"),
        ("RF_max_depth", "RF tree depth", "1, 2, 4, 6", "min"),
        ("RF_max_features", "RF share of predictors per split", "0.15, 0.33, 0.66", "min"),
        ("GBRT_max_depth", "GBRT tree depth", "1, 2, 3", "min"),
        ("GBRT_n_rounds", "GBRT number of trees", "5, 10, 25, 50, 100, 200, 300, 500", "min"),
        ("NN_alpha", "NN weight penalty ($L_2$)", "$10^{-3}$ to $10^{4}$ (8 values, log scale)", "max")]
rows = []
for col, lab, g, kind in grid:
    cells = [lab, g]
    for s_ in ("classic", "extended"):
        v = hp[s_][col]
        gv = GRID_VALUES[col]
        edge_max, edge_min = int(np.isclose(v, max(gv)).sum()), int(np.isclose(v, min(gv)).sum())
        cells.append(f"{edge_max if kind == 'max' else edge_min} ({'max' if kind == 'max' else 'min'})")
    rows.append(" & ".join(cells) + " \\\\")
write("tab_grids", "\n".join([
    "\\begin{tabular}{llrr}", "\\toprule",
    "Hyper-parameter & Grid & \\multicolumn{2}{c}{Years (of 67) at the grid edge} \\\\",
    " & & Classic & Extended \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]))

print("Tables written to", OUT)
