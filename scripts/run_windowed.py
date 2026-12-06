"""D16 windowed model run on FD001 validation only.

uv run python scripts/run_windowed.py

Refuses to run unless the guarded files are committed and clean, so D16
pre-registration is in git history before results exist.
Use --allow-dirty only for dry runs; its output is not a D16 result.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd
import torch
import yaml

from rul_pm.data.labels import add_rul
from rul_pm.data.loader import load_raw
from rul_pm.evaluation.cost import TAIL_L
from rul_pm.evaluation.gates import (
    RATIO_DEFAULT,
    evaluate_gates,
    select_winner,
)
from rul_pm.evaluation.validation import group_folds, sample_cuts
from rul_pm.training.windowed import (
    FIT_SEED,
    WINDOWED_FAMILIES,
    fit_full_for_epochs,
    fit_with_early_stop,
    predict_cuts,
    select_config_for_fold,
)

DATA = "data/raw/train_FD001.txt"
CONFIG = Path("configs/d14_gates.json")
CONTRACT = Path("configs/feature_contract.yaml")
D14_OOF = Path("reports/gates/oof_shortlist.parquet")

GUARDED = [
    str(CONFIG),
    str(CONTRACT),
    "docs/DECISIONS.md",
    "src/rul_pm/training/windowed.py",
]

OUT = Path("reports/windowed")
KEYS = ("ratio", "tail_L", "tail_ceiling", "cost_ceiling", "stability_ceiling")


def load_config() -> dict:
    cfg = json.loads(CONFIG.read_text())

    bad = [k for k in KEYS if cfg.get(k) is None]
    if bad:
        raise SystemExit(f"{CONFIG} is missing values for {bad}")

    if cfg["ratio"] != RATIO_DEFAULT or cfg["tail_L"] != TAIL_L:
        raise SystemExit("config ratio or tail_L disagrees with the code constants")

    return cfg


def check_committed() -> None:
    out = subprocess.run(
        ["git", "status", "--porcelain", "--", *GUARDED],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    if out:
        raise SystemExit(f"commit these first (D16 must precede the run):\n{out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    if not args.allow_dirty:
        check_committed()

    cfg = load_config()

    contract = yaml.safe_load(CONTRACT.read_text())
    features = contract["features"]

    df = add_rul(load_raw(DATA))
    folds = group_folds(df, n_splits=5)

    frames = []
    chosen_records = []

    for fold_i, (tr_idx, va_idx) in enumerate(folds):
        tr = df.iloc[tr_idx]
        va = df.iloc[va_idx]

        for model_name, (arch, configs) in WINDOWED_FAMILIES.items():
            best_config, best_inner_cost, all_scores = select_config_for_fold(
                tr,
                arch,
                configs,
                features,
                seed=FIT_SEED,
            )

            _, _, _, best_epoch = fit_with_early_stop(
                tr,
                arch,
                best_config,
                features,
                seed=FIT_SEED,
            )

            model, scaler, age_denom = fit_full_for_epochs(
                tr,
                arch,
                best_config,
                features,
                epochs=best_epoch,
                seed=FIT_SEED,
            )

            chosen_records.append(
                {
                    "model": model_name,
                    "fold": fold_i,
                    "best_config": best_config,
                    "inner_cost": best_inner_cost,
                    "best_epoch_from_holdout": best_epoch,
                    "all_inner_scores": all_scores,
                }
            )

            for seed in range(5):
                cuts = sample_cuts(va, seed=seed)
                preds = predict_cuts(
                    model,
                    va,
                    cuts,
                    features,
                    scaler,
                    age_denom,
                )

                frames.append(
                    cuts.assign(
                        pred=preds,
                        model=model_name,
                        seed=seed,
                    )
                )

            del model
            torch.cuda.empty_cache()

    oof = pd.concat(frames, ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)

    oof.to_parquet(OUT / "oof_windowed.parquet", index=False)

    (OUT / "chosen_configs_windowed.json").write_text(
        json.dumps(chosen_records, indent=2)
    )

    table = evaluate_gates(oof, cfg, RATIO_DEFAULT)
    table.to_csv(OUT / "gate_table_windowed.csv", index=False)

    print("=== D16 windowed validation gates ===")
    print(table.to_string(index=False))
    print()

    if D14_OOF.exists():
        d14 = pd.read_parquet(D14_OOF)
        combined = pd.concat([d14, oof], ignore_index=True)

        combined_table = evaluate_gates(combined, cfg, RATIO_DEFAULT)
        combined_table.to_csv(OUT / "combined_with_d14.csv", index=False)

        winner = select_winner(combined, cfg, RATIO_DEFAULT)

        print("=== Combined D14 + D16 validation gates ===")
        print(combined_table.to_string(index=False))
        print()

        if winner is None:
            fallback = combined_table.iloc[0]["model"]
            print(f"winner: None")
            print(f"D15 fallback model (lowest mean cost): {fallback}")
        else:
            print(f"winner: {winner}")
    else:
        print(f"missing {D14_OOF}; skipping combined D14 + D16 table")


if __name__ == "__main__":
    main()
