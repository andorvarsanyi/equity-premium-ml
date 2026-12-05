"""
run_forecasts.py
----------------
Command-line entry point that produces and saves all out-of-sample forecasts.

    python -m src.run_forecasts --set classic     # 14 Welch-Goyal predictors
    python -m src.run_forecasts --set extended    # 14 + 8 newer predictors
    python -m src.run_forecasts --set classic --window 30   # 30-year rolling window (robustness)

Running both sets takes roughly 20-40 minutes on a laptop. The results are
written to results/<set>/ so the notebook can load them without re-running.
"""

import argparse

from . import config
from .data import build_panel
from .models import run_recursive_forecasts

PREDICTOR_SETS = {
    "classic": config.CLASSIC_PREDICTORS,
    "extended": config.EXTENDED_PREDICTORS,
}


def main(set_name: str, window_years=None):
    panel = build_panel()
    out = run_recursive_forecasts(panel, PREDICTOR_SETS[set_name], window_years=window_years)

    folder = config.RESULTS / (set_name if window_years is None else f"{set_name}_roll{window_years}")
    folder.mkdir(parents=True, exist_ok=True)
    out["forecasts"].to_csv(folder / "forecasts.csv", index_label="date")
    out["hyperparams"].to_csv(folder / "hyperparams.csv")
    out["lasso_coefs"].to_csv(folder / "lasso_coefs.csv")
    out["importance"].to_csv(folder / "importance.csv", index=False)
    out["train_r2"].to_csv(folder / "train_r2.csv")
    print(f"Saved results to {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=PREDICTOR_SETS, default="classic")
    parser.add_argument("--window", type=int, default=None,
                        help="rolling estimation window in years (default: expanding window)")
    a = parser.parse_args()
    main(a.set, a.window)
