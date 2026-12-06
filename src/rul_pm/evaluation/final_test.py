"""D17 helpers for the one official FD001 test evaluation.

One prediction per test engine at its last observed cycle.
Truth from RUL_FD001.txt, aligned by unit id order.
Primary truth: min(true RUL, 125). Secondary truth: raw true RUL.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rul_pm.evaluation.cost import asymmetric_cost, tail_share
from rul_pm.evaluation.metrics import nasa_score

CAP = 125.0
RATIO = 3.0
N_BOOT = 2000
BOOT_SEED = 0
ALPHA = 0.05


def load_test_truth(path: str | Path, units) -> pd.Series:
    """RUL_FD001.txt row i is the true RUL of engine i+1."""
    vals = np.loadtxt(path, dtype=float).reshape(-1)
    ordered = np.sort(np.asarray(units))

    if vals.shape[0] != ordered.shape[0]:
        raise ValueError(
            f"truth rows {vals.shape[0]} != test engines {ordered.shape[0]}"
        )

    if not np.array_equal(ordered, np.arange(1, ordered.shape[0] + 1)):
        raise ValueError("expected test unit ids to be exactly 1..N")

    if (vals < 0).any():
        raise ValueError("negative true RUL in the answer key")

    return pd.Series(vals, index=ordered, name="rul_true")


def make_test_cuts(test_df: pd.DataFrame, truth: pd.Series) -> pd.DataFrame:
    last = test_df.groupby("unit")["cycle"].max()

    cuts = pd.DataFrame(
        {"unit": last.index.to_numpy(), "cycle": last.to_numpy()}
    )
    cuts["rul_raw"] = cuts["unit"].map(truth).to_numpy(dtype=float)

    if np.isnan(cuts["rul_raw"]).any():
        raise ValueError("missing true RUL for at least one test engine")

    cuts["rul"] = np.minimum(cuts["rul_raw"], CAP)
    return cuts.sort_values("unit").reset_index(drop=True)


def metric_values(y_true, y_pred) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    d = p - y
    late = d > 0

    return {
        "cost_r3": float(asymmetric_cost(y, p, c_late=RATIO)),
        "tail_share": float(tail_share(y, p)),
        "nasa_per_engine": float(nasa_score(y, p) / len(y)),
        "mae": float(np.abs(d).mean()),
        "rmse": float(np.sqrt(np.mean(d**2))),
        "late_fraction": float(late.mean()),
        "mean_late_error": float(d[late].mean()) if late.any() else 0.0,
    }


def bootstrap_cuts_ci(
    y_true,
    y_pred,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """Engine bootstrap. On the test set each engine contributes one cut."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)

    if len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true and y_pred must be non-empty and equal length")

    n = len(y)
    point = metric_values(y, p)

    rng = np.random.default_rng(seed)
    draws = {k: [] for k in point}

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals = metric_values(y[idx], p[idx])
        for k, v in vals.items():
            draws[k].append(v)

    rows = []
    for k, v in point.items():
        lo, hi = np.quantile(draws[k], [alpha / 2, 1 - alpha / 2])
        rows.append(
            {
                "metric": k,
                "point": float(v),
                "ci_low": float(lo),
                "ci_high": float(hi),
            }
        )

    return pd.DataFrame(rows)
