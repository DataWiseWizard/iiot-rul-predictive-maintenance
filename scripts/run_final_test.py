"""D17: the one official FD001 test evaluation, on mlp_window_tuned only.

uv run python scripts/run_final_test.py

Refuses to run unless the guarded files are committed and clean, and refuses
to run twice. There is no --allow-dirty override: a dry run would still spend
the test set.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd
import torch
import yaml

from rul_pm.data.labels import add_rul
from rul_pm.data.loader import load_raw
from rul_pm.evaluation.final_test import (
    BOOT_SEED,
    N_BOOT,
    bootstrap_cuts_ci,
    load_test_truth,
    make_test_cuts,
)
from rul_pm.training.windowed import (
    FIT_SEED,
    MLP_CONFIGS,
    TAU,
    WINDOW,
    fit_full_for_epochs,
    fit_with_early_stop,
    predict_cuts,
    select_config_for_fold,
)

TRAIN = "data/raw/train_FD001.txt"
TEST = "data/raw/test_FD001.txt"
TRUTH = "data/raw/RUL_FD001.txt"

CONTRACT = Path("configs/feature_contract.yaml")
GATES = Path("configs/d14_gates.json")
OUT = Path("reports/final_test")

GUARDED = [
    "docs/DECISIONS.md",
    str(CONTRACT),
    str(GATES),
    "src/rul_pm/training/windowed.py",
    "src/rul_pm/evaluation/final_test.py",
    "scripts/run_final_test.py",
]

COST_CEILING = 30.0
TAIL_CEILING = 0.05


def check_committed() -> None:
    out = subprocess.run(
        ["git", "status", "--porcelain", "--", *GUARDED],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    if out:
        raise SystemExit(f"commit these first (D17 must precede the run):\n{out}")


def git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def main() -> None:
    check_committed()

    lock = OUT / "test_predictions.parquet"
    if lock.exists():
        raise SystemExit(
            f"{lock} exists. D17 allows one test evaluation. "
            "Read the saved report instead of re-running."
        )

    contract = yaml.safe_load(CONTRACT.read_text())
    features = contract["features"]

    train_df = add_rul(load_raw(TRAIN))
    test_df = load_raw(TEST)

    truth = load_test_truth(TRUTH, test_df["unit"].unique())
    cuts = make_test_cuts(test_df, truth)

    train_life = float(train_df.groupby("unit")["cycle"].max().mean())
    implied_life = float((cuts["cycle"] + cuts["rul_raw"]).mean())

    print("=== sanity check (D6), not used for any decision ===")
    print(f"train mean lifetime            : {train_life:.2f}")
    print(f"test last cycle + true RUL mean: {implied_life:.2f}")
    print(f"test engines with true RUL>125 : {int((cuts['rul_raw'] > 125).sum())}")
    print()

    best_config, best_inner_cost, all_scores = select_config_for_fold(
        train_df,
        "mlp",
        MLP_CONFIGS,
        features,
        seed=FIT_SEED,
    )

    _, _, _, best_epoch = fit_with_early_stop(
        train_df,
        "mlp",
        best_config,
        features,
        seed=FIT_SEED,
    )

    model, scaler, age_denom = fit_full_for_epochs(
        train_df,
        "mlp",
        best_config,
        features,
        epochs=best_epoch,
        seed=FIT_SEED,
    )

    preds = predict_cuts(
        model,
        test_df,
        cuts,
        features,
        scaler,
        age_denom,
    )

    cuts["pred"] = preds

    primary = bootstrap_cuts_ci(
        cuts["rul"].to_numpy(), cuts["pred"].to_numpy(), n_boot=N_BOOT, seed=BOOT_SEED
    )
    primary.insert(0, "truth", "capped_125")

    secondary = bootstrap_cuts_ci(
        cuts["rul_raw"].to_numpy(), cuts["pred"].to_numpy(), n_boot=N_BOOT, seed=BOOT_SEED
    )
    secondary.insert(0, "truth", "raw")

    table = pd.concat([primary, secondary], ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)

    record = {
        "decision": "D17",
        "model": "mlp_window_tuned",
        "git_commit": git_head(),
        "gates_sha256": hashlib.sha256(GATES.read_bytes()).hexdigest(),
        "contract_sha256": hashlib.sha256(CONTRACT.read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "n_features": len(features),
        "window": WINDOW,
        "tau": TAU,
        "fit_seed": FIT_SEED,
        "best_config": best_config,
        "inner_cost": best_inner_cost,
        "all_inner_scores": all_scores,
        "best_epoch_from_holdout": best_epoch,
        "age_denom": age_denom,
        "n_train_engines": int(train_df["unit"].nunique()),
        "n_test_engines": int(cuts["unit"].nunique()),
        "train_mean_lifetime": train_life,
        "test_implied_mean_lifetime": implied_life,
        "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "unit": "engine"},
    }

    (OUT / "final_config.json").write_text(json.dumps(record, indent=2))
    cuts.to_parquet(OUT / "test_predictions.parquet", index=False)
    table.to_csv(OUT / "test_metrics.csv", index=False)

    pd.set_option("display.width", 200)

    print("=== final config ===")
    print(f"best_config          : {best_config}")
    print(f"inner cost (ratio 3) : {best_inner_cost:.4f}")
    print(f"best_epoch (holdout) : {best_epoch}")
    print(f"age_denom            : {age_denom:.1f}")
    print()

    print("=== official FD001 test metrics (engine bootstrap, 2000 draws, seed 0) ===")
    print(table.round(4).to_string(index=False))
    print()

    p = table[table["truth"] == "capped_125"].set_index("metric")["point"]
    print("=== descriptive comparison to the validation ceilings (no action taken) ===")
    cost_ok = p["cost_r3"] <= COST_CEILING
    tail_ok = p["tail_share"] <= TAIL_CEILING
    print(f"cost {p['cost_r3']:.4f} vs ceiling {COST_CEILING} -> {cost_ok}")
    print(f"tail {p['tail_share']:.4f} vs ceiling {TAIL_CEILING} -> {tail_ok}")
    print()

    print(f"pred range: {cuts['pred'].min():.2f} to {cuts['pred'].max():.2f}")
    print(f"artifacts written to {OUT}/")


if __name__ == "__main__":
    main()
