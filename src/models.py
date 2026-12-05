"""
models.py
---------
Recursive (expanding-window) out-of-sample forecasting engine.

For every year Y in the out-of-sample period:
    1. Estimation window = all months before January of year Y.
    2. Hyper-parameters are chosen on the last `VALIDATION_MONTHS` of that
       window (models are fitted on the earlier part, scored on this part).
    3. With the chosen hyper-parameters every model is re-fitted on the
       FULL estimation window.
    4. The fitted models forecast the 12 months of year Y, each month using the
       predictor values observed at the end of the previous month.

Re-estimation frequency: hyper-parameters are chosen once a year, but every
model whose fit takes milliseconds is RE-FITTED EVERY MONTH with those
hyper-parameters (historical average, OLS, univariate regressions and their
combination, ridge, lasso, elastic net, PCR and PLS), as in Welch & Goyal
(2008). Only the random forest, gradient boosting and the neural network are
fitted once a year and kept fixed for the 12 months of the year.

Optionally (`window_years`), a ROLLING estimation window of fixed length is
used instead of the expanding window.

Nothing from the forecast year (or later) is ever used for estimation,
scaling or tuning, so the forecasts are genuinely out-of-sample.
"""

from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from . import config

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# --------------------------------------------------------------------------
# Hyper-parameter grids
# --------------------------------------------------------------------------
# Penalized regressions use standardized predictors, so one grid fits all.
RIDGE_ALPHAS = np.logspace(-1, 7, 33)      # up to 1e7 = practically the intercept only
LASSO_ALPHAS = np.logspace(-5, -1.5, 25)
ENET_ALPHAS = np.logspace(-5, 0.0, 26)
ENET_L1 = [0.1, 0.5]
PCR_COMPONENTS = [1, 2, 3, 4, 5]
PLS_COMPONENTS = [1, 2, 3, 4, 5]
RF_GRID = {"max_depth": [1, 2, 4, 6], "max_features": [0.15, 0.33, 0.66]}
GBRT_DEPTHS = [1, 2, 3]
GBRT_ROUNDS = [5, 10, 25, 50, 100, 200, 300, 500]
NN_ALPHAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
NN_SEEDS_TUNE = 3      # networks averaged when tuning
NN_SEEDS_FINAL = 5     # networks averaged for the final forecast (Gu et al., 2020)


def mse(y, f):
    return float(np.mean((np.asarray(y) - np.asarray(f)) ** 2))


# --------------------------------------------------------------------------
# Model builders. Each returns an object with .fit(X, y) and .predict(X).
# --------------------------------------------------------------------------
def build_ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def build_lasso(alpha):
    return make_pipeline(StandardScaler(), Lasso(alpha=alpha, max_iter=20000))


def build_enet(alpha, l1_ratio):
    return make_pipeline(StandardScaler(), ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=20000))


def build_pcr(k):
    return make_pipeline(StandardScaler(), PCA(n_components=k), LinearRegression())


class PLS:
    """Partial least squares regression (supervised dimension reduction, Kelly & Pruitt, 2013)."""

    def __init__(self, k):
        self.k = k

    def fit(self, X, y):
        self.m = PLSRegression(n_components=self.k, scale=True).fit(X, y)
        return self

    def predict(self, X):
        return np.ravel(self.m.predict(X))


def build_pls(k):
    return PLS(k)


def build_rf(max_depth, max_features):
    return RandomForestRegressor(
        n_estimators=300, max_depth=max_depth, max_features=max_features,
        min_samples_leaf=10, n_jobs=1, random_state=config.RANDOM_SEED,
    )


def build_gbrt(max_depth, n_rounds):
    return XGBRegressor(
        n_estimators=n_rounds, max_depth=max_depth, learning_rate=0.01,
        subsample=0.7, colsample_bytree=0.7, min_child_weight=10,
        reg_lambda=1.0, n_jobs=1, random_state=config.RANDOM_SEED, verbosity=0,
    )


class NeuralNetEnsemble:
    """
    Average of several small feed-forward networks (two hidden layers: 32 and
    16 ReLU units, like 'NN2' in Gu, Kelly & Xiu, 2020). Averaging networks
    trained from different random starting values reduces the noise of any
    single network. Inputs and the target are standardized inside the class.

    Early stopping is CHRONOLOGICAL: the last 15% of the rows passed to fit()
    (rows are in time order) are held out as an early-stopping sample, and
    training stops when the loss on that block has not improved for
    `patience` epochs. The network with the best held-out loss is kept. This
    follows the same time-ordered logic as the rest of the tuning procedure
    (scikit-learn's built-in early stopping would use a random split).
    """

    HOLDOUT_SHARE = 0.15
    MAX_EPOCHS = 300
    PATIENCE = 20

    def __init__(self, alpha, n_seeds=NN_SEEDS_FINAL, full_refit=False):
        self.alpha = alpha
        self.n_seeds = n_seeds
        # full_refit=True (used for the final forecasting model): the stopping epoch is found
        # with the chronological hold-out as above, and the network is then re-trained from the
        # same starting values on ALL rows for the same number of gradient steps, so the most
        # recent 15% of the estimation window is not left out of the final fit.
        self.full_refit = full_refit

    def _fit_one(self, Xs, ys, seed):
        n_hold = int(round(self.HOLDOUT_SHARE * len(ys)))
        X_tr, y_tr, X_ho, y_ho = Xs[:-n_hold], ys[:-n_hold], Xs[-n_hold:], ys[-n_hold:]
        net = MLPRegressor(
            hidden_layer_sizes=(32, 16), activation="relu", alpha=self.alpha,
            learning_rate_init=1e-3, batch_size=64, random_state=seed,
        )
        best_loss, best_state, wait, best_epoch = np.inf, None, 0, 1
        for epoch in range(1, self.MAX_EPOCHS + 1):
            net.partial_fit(X_tr, y_tr)               # one pass over the training rows
            loss = mse(y_ho, net.predict(X_ho))
            if loss < best_loss - 1e-9:
                best_loss, wait, best_epoch = loss, 0, epoch
                best_state = ([c.copy() for c in net.coefs_], [b.copy() for b in net.intercepts_])
            else:
                wait += 1
                if wait >= self.PATIENCE:
                    break
        if not self.full_refit:
            net.coefs_, net.intercepts_ = best_state
            return net
        # Re-train on all rows with the same number of mini-batch updates as the best epoch.
        n_epochs = max(1, int(round(best_epoch * len(y_tr) / len(ys))))
        full = MLPRegressor(
            hidden_layer_sizes=(32, 16), activation="relu", alpha=self.alpha,
            learning_rate_init=1e-3, batch_size=64, random_state=seed,
        )
        for _ in range(n_epochs):
            full.partial_fit(Xs, ys)
        self.epochs_used_ = n_epochs
        return full

    def fit(self, X, y):
        self.x_scaler = StandardScaler().fit(X)
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y))
        Xs = self.x_scaler.transform(X)
        ys = (np.asarray(y) - self.y_mean) / self.y_std
        self.nets = [self._fit_one(Xs, ys, config.RANDOM_SEED + s) for s in range(self.n_seeds)]
        return self

    def predict(self, X):
        Xs = self.x_scaler.transform(X)
        pred = np.mean([n.predict(Xs) for n in self.nets], axis=0)
        return pred * self.y_std + self.y_mean


# --------------------------------------------------------------------------
# Tuning helpers
# --------------------------------------------------------------------------
def tune_grid(builder, grid, X_tr, y_tr, X_va, y_va):
    """Fit `builder(**params)` for every combination in `grid`; return best params."""
    keys = list(grid)
    best, best_loss = None, np.inf
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        loss = mse(y_va, builder(**params).fit(X_tr, y_tr).predict(X_va))
        if loss < best_loss:
            best, best_loss = params, loss
    return best


def tune_gbrt(X_tr, y_tr, X_va, y_va):
    """Tune depth and number of boosting rounds (rounds read off one fit per depth)."""
    best, best_loss = None, np.inf
    for depth in GBRT_DEPTHS:
        model = build_gbrt(depth, max(GBRT_ROUNDS)).fit(X_tr, y_tr)
        for n in GBRT_ROUNDS:
            loss = mse(y_va, model.predict(X_va, iteration_range=(0, n)))
            if loss < best_loss:
                best, best_loss = {"max_depth": depth, "n_rounds": n}, loss
    return best


def variable_importance(model, X, y):
    """
    Importance of each predictor as the drop in in-sample R^2 when that
    predictor is set to its sample mean (Gu, Kelly & Xiu, 2020).
    """
    def r2(f):
        return 1 - mse(y, f) / np.var(y)

    base = r2(model.predict(X))
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        Xj = X.copy()
        Xj[:, j] = X[:, j].mean()
        out[j] = base - r2(model.predict(Xj))
    return out


# --------------------------------------------------------------------------
# Main engine
# --------------------------------------------------------------------------
def monthly_linear_forecasts(X_all, y_all, test_idx, window=None):
    """
    One-step-ahead forecasts of the *linear* models, re-estimated EVERY month
    (as in Welch & Goyal, 2008, and Rapach et al., 2010).

    For forecast row i, only rows 0..i-1 are used (or the last `window` of them
    for a rolling window). Returns a dict with HA, OLS, UNI_<j> (columns of X)
    and COMB as arrays aligned with `test_idx`. These models are cheap, so
    monthly re-estimation costs milliseconds; the slow ML models stay annual.
    """
    n_pred = X_all.shape[1]
    out = {"HA": [], "OLS": []}
    uni = [[] for _ in range(n_pred)]
    for i in test_idx:
        lo = 0 if window is None else max(0, i - window)
        X, y = X_all[lo:i], y_all[lo:i]
        x_new = X_all[i]
        out["HA"].append(y.mean())
        A = np.column_stack([np.ones(len(X)), X])
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        out["OLS"].append(beta[0] + x_new @ beta[1:])
        yc = y - y.mean()
        for j in range(n_pred):
            xc = X[:, j] - X[:, j].mean()
            b = (xc @ yc) / (xc @ xc)
            uni[j].append(y.mean() + b * (x_new[j] - X[:, j].mean()))
    res = {k: np.asarray(v) for k, v in out.items()}
    for j in range(n_pred):
        res[f"UNI_{j}"] = np.asarray(uni[j])
    res["COMB"] = np.mean([res[f"UNI_{j}"] for j in range(n_pred)], axis=0)
    return res


def run_rolling_window_forecasts(panel, predictors, window_years):
    """
    Robustness: HA, OLS, COMB and PCR with a ROLLING estimation window of
    `window_years` years instead of the expanding window. Linear models are
    re-estimated monthly; PCR is re-tuned and re-fitted once a year.
    """
    y_all = panel["eq_prem"].to_numpy()
    X_all = panel[predictors].to_numpy()
    dates = panel.index
    w = 12 * window_years
    rows = []
    for year in range(pd.Timestamp(config.OOS_START).year, dates[-1].year + 1):
        test_idx = np.where(dates.year == year)[0]
        lin = monthly_linear_forecasts(X_all, y_all, test_idx, window=w)
        i0 = test_idx[0]
        X_tr, y_tr = X_all[max(0, i0 - w):i0], y_all[max(0, i0 - w):i0]
        n_va = config.VALIDATION_MONTHS
        p = tune_grid(build_pcr, {"k": PCR_COMPONENTS}, X_tr[:-n_va], y_tr[:-n_va], X_tr[-n_va:], y_tr[-n_va:])
        pcr = build_pcr(**p).fit(X_tr, y_tr).predict(X_all[test_idx])
        rows.append(pd.DataFrame({"HA": lin["HA"], "OLS": lin["OLS"], "COMB": lin["COMB"],
                                  "PCR": pcr}, index=dates[test_idx]))
    return pd.concat(rows)


MONTHLY_REFIT = ("RIDGE", "LASSO", "ENET", "PCR", "PLS")   # cheap models re-fitted every month


def run_recursive_forecasts(panel: pd.DataFrame, predictors: list[str], verbose=True, window_years=None):
    """
    Produce monthly out-of-sample forecasts for every model.

    Returns a dict with
        forecasts   : DataFrame (OOS months x models), incl. univariate forecasts
        hyperparams : DataFrame (refit year x chosen hyper-parameters)
        lasso_coefs : DataFrame (refit year x predictor) of standardized coefs
        importance  : long DataFrame (year, model, predictor, importance)
        train_r2    : DataFrame (refit year x model) of in-sample R^2
    """
    y_all = panel["eq_prem"].to_numpy()
    X_all = panel[predictors].to_numpy()
    dates = panel.index
    oos_years = range(pd.Timestamp(config.OOS_START).year, dates[-1].year + 1)

    forecasts, hyper_rows, lasso_rows, imp_rows, r2_rows = [], [], [], [], []
    t0 = time.time()

    for year in oos_years:
        train = dates < pd.Timestamp(f"{year}-01-01")
        if window_years is not None:                   # rolling window of fixed length
            train &= dates >= pd.Timestamp(f"{year - window_years}-01-01")
        test = dates.year == year
        X_tr_full, y_tr_full = X_all[train], y_all[train]
        X_te = X_all[test]

        # Inner split for tuning: last VALIDATION_MONTHS months are the validation set.
        n_va = config.VALIDATION_MONTHS
        X_fit, y_fit = X_tr_full[:-n_va], y_tr_full[:-n_va]
        X_va, y_va = X_tr_full[-n_va:], y_tr_full[-n_va:]

        f = {}
        fitted = {}
        hp = {"year": year}

        # 1) Benchmark: prevailing historical average of the equity premium.
        f["HA"] = np.full(test.sum(), y_tr_full.mean())

        # 2) OLS with all predictors ("kitchen sink", Welch & Goyal, 2008).
        fitted["OLS"] = LinearRegression().fit(X_tr_full, y_tr_full)

        # 3) Univariate predictive regressions, one per predictor, and their
        #    equal-weighted combination (Rapach, Strauss & Zhou, 2010).
        uni = []
        for j, name in enumerate(predictors):
            m = LinearRegression().fit(X_tr_full[:, [j]], y_tr_full)
            f[f"UNI_{name}"] = m.predict(X_te[:, [j]])
            uni.append(f[f"UNI_{name}"])
        f["COMB"] = np.mean(uni, axis=0)

        # 4) Penalized linear models.
        p = tune_grid(build_ridge, {"alpha": RIDGE_ALPHAS}, X_fit, y_fit, X_va, y_va)
        fitted["RIDGE"] = build_ridge(**p).fit(X_tr_full, y_tr_full)
        hp["RIDGE_alpha"] = p["alpha"]

        p = tune_grid(build_lasso, {"alpha": LASSO_ALPHAS}, X_fit, y_fit, X_va, y_va)
        fitted["LASSO"] = build_lasso(**p).fit(X_tr_full, y_tr_full)
        hp["LASSO_alpha"] = p["alpha"]
        lasso_rows.append({"year": year, **dict(zip(predictors, fitted["LASSO"][-1].coef_))})

        p = tune_grid(build_enet, {"alpha": ENET_ALPHAS, "l1_ratio": ENET_L1},
                      X_fit, y_fit, X_va, y_va)
        fitted["ENET"] = build_enet(**p).fit(X_tr_full, y_tr_full)
        hp["ENET_alpha"], hp["ENET_l1"] = p["alpha"], p["l1_ratio"]

        # 5) Principal component regression (dimension reduction).
        p = tune_grid(build_pcr, {"k": PCR_COMPONENTS}, X_fit, y_fit, X_va, y_va)
        fitted["PCR"] = build_pcr(**p).fit(X_tr_full, y_tr_full)
        hp["PCR_k"] = p["k"]

        # 5b) Partial least squares (supervised dimension reduction).
        p = tune_grid(build_pls, {"k": PLS_COMPONENTS}, X_fit, y_fit, X_va, y_va)
        fitted["PLS"] = build_pls(**p).fit(X_tr_full, y_tr_full)
        hp["PLS_k"] = p["k"]
        hp_builders = {"RIDGE": (build_ridge, {"alpha": hp["RIDGE_alpha"]}),
                       "LASSO": (build_lasso, {"alpha": hp["LASSO_alpha"]}),
                       "ENET": (build_enet, {"alpha": hp["ENET_alpha"], "l1_ratio": hp["ENET_l1"]}),
                       "PCR": (build_pcr, {"k": hp["PCR_k"]}),
                       "PLS": (build_pls, {"k": hp["PLS_k"]})}

        # 6) Tree ensembles.
        p = tune_grid(build_rf, RF_GRID, X_fit, y_fit, X_va, y_va)
        fitted["RF"] = build_rf(**p).fit(X_tr_full, y_tr_full)
        hp["RF_max_depth"], hp["RF_max_features"] = p["max_depth"], p["max_features"]

        p = tune_gbrt(X_fit, y_fit, X_va, y_va)
        fitted["GBRT"] = build_gbrt(**p).fit(X_tr_full, y_tr_full)
        hp["GBRT_max_depth"], hp["GBRT_n_rounds"] = p["max_depth"], p["n_rounds"]

        # 7) Neural network ensemble.
        p = tune_grid(lambda alpha: NeuralNetEnsemble(alpha, NN_SEEDS_TUNE),
                      {"alpha": NN_ALPHAS}, X_fit, y_fit, X_va, y_va)
        fitted["NN"] = NeuralNetEnsemble(p["alpha"], NN_SEEDS_FINAL, full_refit=True).fit(X_tr_full, y_tr_full)
        hp["NN_alpha"] = p["alpha"]

        # Forecasts, in-sample fit and variable importance of the fitted models.
        r2_row = {"year": year}
        for name, model in fitted.items():
            f[name] = model.predict(X_te)
            r2_row[name] = 1 - mse(y_tr_full, model.predict(X_tr_full)) / np.var(y_tr_full)
            if name in ("LASSO", "RIDGE", "RF", "GBRT", "NN"):   # measured on the January fit
                imp = variable_importance(model, X_tr_full, y_tr_full)
                imp_rows += [{"year": year, "model": name, "predictor": v, "importance": i}
                             for v, i in zip(predictors, imp)]

        # 7b) Linear benchmark models are re-estimated every MONTH of the test
        #     year (they overwrite the annual versions fitted above).
        test_idx = np.where(test)[0]
        win = None if window_years is None else 12 * window_years
        lin = monthly_linear_forecasts(X_all, y_all, test_idx, window=win)
        f["HA"], f["OLS"], f["COMB"] = lin["HA"], lin["OLS"], lin["COMB"]
        for j, name in enumerate(predictors):
            f[f"UNI_{name}"] = lin[f"UNI_{j}"]
        # 7c) Penalized regressions, PCR and PLS: hyper-parameters fixed for the year,
        #     coefficients re-estimated every month on all data before that month.
        for name, (builder, params) in hp_builders.items():
            preds = []
            for i in test_idx:
                lo = 0 if win is None else max(0, i - win)
                preds.append(builder(**params).fit(X_all[lo:i], y_all[lo:i]).predict(X_all[[i]])[0])
            f[name] = np.asarray(preds)

        # 8) Simple average of the three non-linear ML models.
        f["ENS"] = (f["RF"] + f["GBRT"] + f["NN"]) / 3

        forecasts.append(pd.DataFrame(f, index=dates[test]))
        hyper_rows.append(hp)
        r2_rows.append(r2_row)
        if verbose:
            print(f"{year}: done ({time.time() - t0:,.0f}s elapsed)", flush=True)

    return {
        "forecasts": pd.concat(forecasts),
        "hyperparams": pd.DataFrame(hyper_rows).set_index("year"),
        "lasso_coefs": pd.DataFrame(lasso_rows).set_index("year"),
        "importance": pd.DataFrame(imp_rows),
        "train_r2": pd.DataFrame(r2_rows).set_index("year"),
    }
