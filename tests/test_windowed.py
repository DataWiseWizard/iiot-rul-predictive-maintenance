import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from rul_pm.training.windowed import (
    build_cut_windows,
    build_train_windows,
    make_model,
)

FEATURES = ["s1", "s2"]
WINDOW_TEST = 5


def make_df() -> pd.DataFrame:
    rows = []

    for unit in [1, 2]:
        for cycle in range(1, 8):
            rows.append(
                {
                    "unit": unit,
                    "cycle": cycle,
                    "s1": float(cycle + unit),
                    "s2": float(cycle) * 0.5,
                    "rul": float(max(0, 20 - cycle)),
                    "rul_raw": float(max(0, 20 - cycle)),
                }
            )

    return pd.DataFrame(rows)


def test_train_windows_shape() -> None:
    df = make_df()
    scaler = StandardScaler().fit(df[FEATURES].to_numpy(dtype=float))

    X, y, lengths = build_train_windows(
        df,
        FEATURES,
        scaler,
        age_denom=7.0,
        window=WINDOW_TEST,
    )

    assert X.shape == (len(df), WINDOW_TEST, len(FEATURES) + 2)
    assert y.shape == (len(df),)
    assert lengths.min() >= 1
    assert lengths.max() <= WINDOW_TEST

    # First row has only one real time step: last mask is 1, first mask is 0.
    assert X[0, -1, -1] == 1.0
    assert X[0, 0, -1] == 0.0


def test_cut_windows_shape() -> None:
    df = make_df()
    scaler = StandardScaler().fit(df[FEATURES].to_numpy(dtype=float))

    cuts = df.groupby("unit", as_index=False).tail(1)

    X, y, lengths = build_cut_windows(
        df,
        cuts,
        FEATURES,
        scaler,
        age_denom=7.0,
        window=WINDOW_TEST,
    )

    assert X.shape == (len(cuts), WINDOW_TEST, len(FEATURES) + 2)
    assert lengths.tolist() == [WINDOW_TEST, WINDOW_TEST]


@pytest.mark.parametrize(
    "arch,config",
    [
        ("mlp", {"hidden": (8,), "dropout": 0.1}),
        ("cnn", {"channels": 4, "kernel": 3, "dropout": 0.1}),
        ("gru", {"hidden": 4, "layers": 1, "dropout": 0.1}),
    ],
)
def test_model_forward(arch: str, config: dict) -> None:
    model = make_model(
        arch,
        config,
        input_channels=4,
        window=WINDOW_TEST,
    )

    x = torch.zeros(2, WINDOW_TEST, 4)
    lengths = torch.tensor([WINDOW_TEST, 3], dtype=torch.int64)

    out = model(x, lengths)

    assert out.shape == (2, 1)
