"""D14 OOF diagnostics: cutoff distribution and tail-error structure.

Reads reports/gates/oof_shortlist.parquet and does not retrain anything.

Usage:
    uv run python scripts/diagnose_d14_tail_and_cuts.py

Outputs:
    Printed summary.
    CSV files in reports/diagnostics/.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rul_pm.evaluation.cost import TAIL_L, asymmetric_cost, tail_share

OOF_PATH = Path("reports/gates/oof_shortlist.parquet")
OUT_DIR = Path("reports/diagnostics")

RATIO = 3.0
COST_CEILING = 30.0
TAIL_CEILING = 0.05
CUTS_MODEL = "ridge"

RUL_BINS = [0, 20, 40, 60, 80, 100, 126]
CYCLE_BINS = [0, 20, 30, 40, 60, 100, 10_000]
WINDOW_CANDIDATES = [10, 20, 30, 40, 60, 80, 100]


def q95(s: pd.Series) -> float:
    return float(s.quantile(0.95))


def summarize_cutoff_frame(t: pd.DataFrame, label: object) -> dict:
    row = {
        "seed": label,
        "n_cuts": len(t),
        "cycle_min": float(t["cycle"].min()),
        "cycle_p10": float(t["cycle"].quantile(0.10)),
        "cycle_p25": float(t["cycle"].quantile(0.25)),
        "cycle_median": float(t["cycle"].quantile(0.50)),
        "cycle_p75": float(t["cycle"].quantile(0.75)),
        "cycle_p90": float(t["cycle"].quantile(0.90)),
        "cycle_max": float(t["cycle"].max()),
    }

    if "rul_raw" in t.columns:
        row.update(
            {
                "rul_raw_min": float(t["rul_raw"].min()),
                "rul_raw_median": float(t["rul_raw"].median()),
                "rul_raw_max": float(t["rul_raw"].max()),
                "pct_rul_raw_gt_125": 100.0 * float((t["rul_raw"] > 125).mean()),
            }
        )
    else:
        row.update(
            {
                "rul_raw_min": np.nan,
                "rul_raw_median": np.nan,
                "rul_raw_max": np.nan,
                "pct_rul_raw_gt_125": np.nan,
            }
        )

    for w in WINDOW_CANDIDATES:
        row[f"pct_cycle_lt_{w}"] = 100.0 * float((t["cycle"] < w).mean())

    return row


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not OOF_PATH.exists():
        raise SystemExit(f"missing {OOF_PATH}; run scripts/run_shortlist.py first")

    df = pd.read_parquet(OOF_PATH)

    required = {"model", "seed", "unit", "cycle", "rul", "pred"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"missing columns in OOF parquet: {sorted(missing)}")

    df["d"] = df["pred"] - df["rul"]
    df["abs_d"] = df["d"].abs()
    df["late"] = df["d"] > 0
    df["late_tail"] = df["d"] > TAIL_L
    df["early_large"] = df["d"] < -TAIL_L

    # The validation cuts are the same for every model within a seed.
    if CUTS_MODEL in df["model"].unique():
        cuts = df[df["model"] == CUTS_MODEL].copy()
    else:
        cuts = df.drop_duplicates(subset=["seed", "unit"]).copy()

    if cuts.duplicated(subset=["seed", "unit"]).any():
        raise SystemExit("duplicate (seed, unit) rows found while building cutoff frame")

    cutoff_rows = [summarize_cutoff_frame(t, seed) for seed, t in cuts.groupby("seed")]
    cutoff_rows.append(summarize_cutoff_frame(cuts, "all"))
    cutoff = pd.DataFrame(cutoff_rows).round(2)

    model_rows = []
    for m, t in df.groupby("model"):
        mean_cost = asymmetric_cost(t["rul"], t["pred"], c_late=RATIO)
        tail = tail_share(t["rul"], t["pred"])

        model_rows.append(
            {
                "model": m,
                "n_cuts": len(t),
                "mean_cost_r3": mean_cost,
                "tail_share_d14": tail,
                "tail_count": int(t["late_tail"].sum()),
                "pass_cost": mean_cost <= COST_CEILING,
                "pass_tail": tail <= TAIL_CEILING,
                "late_fraction": float(t["late"].mean()),
                "mean_late_error": (
                    float(t.loc[t["late"], "d"].mean()) if t["late"].any() else np.nan
                ),
                "p95_d": q95(t["d"]),
                "p95_abs_d": q95(t["abs_d"]),
                "share_abs_gt_20": float((t["abs_d"] > TAIL_L).mean()),
                "share_early_large": float(t["early_large"].mean()),
                "pred_min": float(t["pred"].min()),
                "pred_max": float(t["pred"].max()),
            }
        )

    model_summary = (
        pd.DataFrame(model_rows)
        .sort_values(["mean_cost_r3", "tail_share_d14"])
        .round(4)
        .reset_index(drop=True)
    )

    df["rul_bin"] = pd.cut(df["rul"], RUL_BINS, right=False, include_lowest=True)
    tail_by_rul = (
        df.groupby(["model", "rul_bin"], observed=True)
        .agg(
            n=("d", "size"),
            mean_true=("rul", "mean"),
            mean_pred=("pred", "mean"),
            mean_d=("d", "mean"),
            p95_d=("d", q95),
            tail_count=("late_tail", "sum"),
            tail_share=("late_tail", "mean"),
            early_large_count=("early_large", "sum"),
        )
        .reset_index()
        .round(3)
    )

    df["cycle_bin"] = pd.cut(df["cycle"], CYCLE_BINS, right=False, include_lowest=True)
    tail_by_cycle = (
        df.groupby(["model", "cycle_bin"], observed=True)
        .agg(
            n=("d", "size"),
            mean_true=("rul", "mean"),
            mean_pred=("pred", "mean"),
            mean_d=("d", "mean"),
            p95_d=("d", q95),
            tail_count=("late_tail", "sum"),
            tail_share=("late_tail", "mean"),
        )
        .reset_index()
        .round(3)
    )

    tail_only = df[df["late_tail"]]
    if tail_only.empty:
        top_engines = pd.DataFrame(
            columns=["model", "unit", "tail_count", "total_tail", "rank", "share_of_model_tail"]
        )
    else:
        top_engines = (
            tail_only.groupby(["model", "unit"])
            .size()
            .reset_index(name="tail_count")
        )

        total_tail = (
            df.groupby("model")["late_tail"]
            .sum()
            .reset_index(name="total_tail")
        )

        top_engines = top_engines.merge(total_tail, on="model")
        top_engines["rank"] = (
            top_engines.groupby("model")["tail_count"]
            .rank(method="first", ascending=False)
        )
        top_engines = top_engines[top_engines["rank"] <= 10].copy()
        top_engines["share_of_model_tail"] = (
            top_engines["tail_count"] / top_engines["total_tail"]
        ).round(3)
        top_engines = top_engines.sort_values(["model", "rank"]).reset_index(drop=True)

    cutoff.to_csv(OUT_DIR / "cutoff_distribution.csv", index=False)
    model_summary.to_csv(OUT_DIR / "model_summary.csv", index=False)
    tail_by_rul.to_csv(OUT_DIR / "tail_by_rul_bin.csv", index=False)
    tail_by_cycle.to_csv(OUT_DIR / "tail_by_cycle_bin.csv", index=False)
    top_engines.to_csv(OUT_DIR / "top_tail_engines.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)

    print("=== Cutoff distribution ===")
    print(cutoff.to_string(index=False))
    print()

    print("=== Model summary (D14 gates: cost <= 30, tail <= 0.05) ===")
    print(model_summary.to_string(index=False))
    print()

    print("=== Tail by capped true-RUL bin ===")
    print(tail_by_rul.to_string(index=False))
    print()

    print("=== Tail by cutoff-cycle bin ===")
    print(tail_by_cycle.to_string(index=False))
    print()

    print("=== Top engines by late-tail count ===")
    print(top_engines.to_string(index=False))
    print()

    print(f"CSVs written to {OUT_DIR}/")


if __name__ == "__main__":
    main()