"""D16 windowed neural models for FD001.

Contract:
- W = 30 trailing cycles.
- 17 contract features, scaled per training stage.
- normalized_age = cycle / age_denom.
- padding_mask channel.
- Target: capped RUL [0, 125], unscaled.
- Loss: pinball tau = 0.35.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from rul_pm.evaluation.cost import asymmetric_cost
from rul_pm.evaluation.validation import group_folds, sample_cuts

WINDOW = 30
TARGET_MIN = 0.0
TARGET_MAX = 125.0

TAU = 0.35
COST_RATIO = 3.0
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 128
MAX_EPOCHS = 30
PATIENCE = 6
STOP_FRACTION = 0.2
STOP_SEED = 999
FIT_SEED = 0
INNER_SEEDS = (100, 101, 102)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MLP_CONFIGS = [
    {"hidden": (64,), "dropout": 0.2},
    {"hidden": (128,), "dropout": 0.3},
    {"hidden": (64, 32), "dropout": 0.3},
]

CNN_CONFIGS = [
    {"channels": 16, "kernel": 3, "dropout": 0.2},
    {"channels": 32, "kernel": 3, "dropout": 0.3},
    {"channels": 32, "kernel": 5, "dropout": 0.3},
]

GRU_CONFIGS = [
    {"hidden": 32, "layers": 1, "dropout": 0.2},
    {"hidden": 64, "layers": 1, "dropout": 0.3},
    {"hidden": 64, "layers": 2, "dropout": 0.3},
]

WINDOWED_FAMILIES = {
    "mlp_window_tuned": ("mlp", MLP_CONFIGS),
    "cnn_window_tuned": ("cnn", CNN_CONFIGS),
    "gru_window_tuned": ("gru", GRU_CONFIGS),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def engine_train_stop_split(
    df: pd.DataFrame,
    seed: int = STOP_SEED,
    stop_fraction: float = STOP_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    units = np.array(sorted(df["unit"].unique()))

    if len(units) <= 3:
        return df, df.iloc[0:0]

    rng = np.random.default_rng(seed)
    rng.shuffle(units)

    n_stop = max(1, int(round(len(units) * stop_fraction)))
    stop_units = set(units[:n_stop])

    stop_df = df[df["unit"].isin(stop_units)].copy()
    fit_df = df[~df["unit"].isin(stop_units)].copy()
    return fit_df, stop_df


def fit_feature_scaler(df: pd.DataFrame, features: list[str]) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(df[features].to_numpy(dtype=float))
    return scaler


def _engine_sequences(
    df: pd.DataFrame,
    features: list[str],
    scaler: StandardScaler,
    age_denom: float,
) -> dict:
    out = {}

    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit", sort=False):
        feats = scaler.transform(g[features].to_numpy(dtype=float))
        ages = (g["cycle"].to_numpy(dtype=float) / float(age_denom)).reshape(-1, 1)
        cycles = g["cycle"].to_numpy()
        out[unit] = (cycles, np.hstack([feats, ages]))

    return out


def _pad_sequence(seq: np.ndarray, window: int) -> tuple[np.ndarray, int]:
    length = min(len(seq), window)
    pad = window - length
    feat_dim = seq.shape[1]

    x = np.zeros((window, feat_dim + 1), dtype=np.float32)

    if length:
        x[pad:, :feat_dim] = seq[-length:]
        x[pad:, feat_dim] = 1.0

    return x, length


def build_train_windows(
    df: pd.DataFrame,
    features: list[str],
    scaler: StandardScaler,
    age_denom: float,
    window: int = WINDOW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seqs = _engine_sequences(df, features, scaler, age_denom)

    X, y, lengths = [], [], []

    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit", sort=False):
        _, arr = seqs[unit]
        rul = g["rul"].to_numpy(dtype=float)

        for i in range(len(g)):
            start = max(0, i + 1 - window)
            x, length = _pad_sequence(arr[start : i + 1], window)
            X.append(x)
            y.append(rul[i])
            lengths.append(length)

    return (
        np.stack(X),
        np.asarray(y, dtype=np.float32),
        np.asarray(lengths, dtype=np.int64),
    )


def build_cut_windows(
    full_df: pd.DataFrame,
    cuts: pd.DataFrame,
    features: list[str],
    scaler: StandardScaler,
    age_denom: float,
    window: int = WINDOW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seqs = _engine_sequences(full_df, features, scaler, age_denom)

    X, y, lengths = [], [], []

    for row in cuts.itertuples(index=False):
        cycles, arr = seqs[row.unit]
        idx = int(np.searchsorted(cycles, row.cycle))

        if idx >= len(cycles) or cycles[idx] != row.cycle:
            raise ValueError(f"cut cycle {row.cycle} not found for unit {row.unit}")

        start = max(0, idx + 1 - window)
        x, length = _pad_sequence(arr[start : idx + 1], window)

        X.append(x)
        y.append(float(row.rul))
        lengths.append(length)

    return (
        np.stack(X),
        np.asarray(y, dtype=np.float32),
        np.asarray(lengths, dtype=np.int64),
    )


class WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, lengths: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        self.lengths = torch.from_numpy(lengths)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.X[i], self.y[i], self.lengths[i]


def collate_windows(batch):
    x = torch.stack([item[0] for item in batch])
    y = torch.stack([item[1] for item in batch])
    lengths = torch.stack([item[2] for item in batch])
    return x, y, lengths


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    lengths: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    ds = WindowDataset(X, y, lengths)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_windows,
    )


class WindowMLP(nn.Module):
    def __init__(self, window: int, channels: int, hidden: tuple[int, ...], dropout: float):
        super().__init__()

        layers = []
        in_dim = window * channels

        for h in hidden:
            layers.extend(
                [
                    nn.Linear(in_dim, h),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = h

        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, lengths=None):
        return self.net(x.flatten(1))


class WindowCNN(nn.Module):
    def __init__(self, channels_in: int, channels_out: int, kernel: int, dropout: float):
        super().__init__()

        self.relu = nn.ReLU()
        self.conv = nn.Conv1d(channels_in, channels_out, kernel_size=kernel, padding=kernel // 2)
        self.pool = nn.MaxPool1d(2)
        self.adaptive = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels_out, 1)

    def forward(self, x, lengths=None):
        x = x.transpose(1, 2)
        x = self.relu(self.conv(x))
        x = self.pool(x)
        x = self.adaptive(x).flatten(1)
        x = self.dropout(x)
        return self.head(x)


class WindowGRU(nn.Module):
    def __init__(self, channels_in: int, hidden: int, layers: int, dropout: float):
        super().__init__()

        self.gru = nn.GRU(
            input_size=channels_in,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths=lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, h_n = self.gru(packed)
        z = h_n[-1]
        z = self.dropout(z)
        return self.head(z)


def make_model(arch: str, config: dict, input_channels: int, window: int = WINDOW) -> nn.Module:
    if arch == "mlp":
        return WindowMLP(
            window=window,
            channels=input_channels,
            hidden=tuple(config["hidden"]),
            dropout=float(config["dropout"]),
        )

    if arch == "cnn":
        return WindowCNN(
            channels_in=input_channels,
            channels_out=int(config["channels"]),
            kernel=int(config["kernel"]),
            dropout=float(config["dropout"]),
        )

    if arch == "gru":
        return WindowGRU(
            channels_in=input_channels,
            hidden=int(config["hidden"]),
            layers=int(config["layers"]),
            dropout=float(config["dropout"]),
        )

    raise ValueError(f"unknown arch: {arch}")


def pinball_loss(pred: torch.Tensor, true: torch.Tensor, tau: float = TAU) -> torch.Tensor:
    diff = true - pred
    return torch.where(diff >= 0, tau * diff, (tau - 1.0) * diff).mean()


def _train_one_epoch(model, loader, optimizer) -> None:
    model.train()

    for x, y, lengths in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        lengths = lengths.to(DEVICE)

        optimizer.zero_grad()
        pred = model(x, lengths).squeeze(-1)
        loss = pinball_loss(pred, y, TAU)
        loss.backward()
        optimizer.step()


def _predict_model(model, X: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.empty(0, dtype=float)

    model.eval()

    y_dummy = np.zeros(len(X), dtype=np.float32)
    loader = _make_loader(X, y_dummy, lengths, batch_size=512, shuffle=False)

    preds = []

    with torch.no_grad():
        for x, _, length_batch in loader:
            x = x.to(DEVICE)
            length_batch = length_batch.to(DEVICE)
            pred = model(x, length_batch).squeeze(-1)
            preds.append(pred.cpu().numpy())

    pred = np.concatenate(preds)
    return np.clip(pred, TARGET_MIN, TARGET_MAX)


def fit_with_early_stop(
    train_df: pd.DataFrame,
    arch: str,
    config: dict,
    features: list[str],
    seed: int = FIT_SEED,
) -> tuple[nn.Module, StandardScaler, float, int]:
    set_seed(seed)

    fit_df, stop_df = engine_train_stop_split(train_df)

    age_denom = float(fit_df["cycle"].max())
    scaler = fit_feature_scaler(fit_df, features)

    X_train, y_train, l_train = build_train_windows(
        fit_df,
        features,
        scaler,
        age_denom,
    )

    input_channels = X_train.shape[2]
    model = make_model(arch, config, input_channels, window=WINDOW)
    model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    train_loader = _make_loader(X_train, y_train, l_train, BATCH_SIZE, shuffle=True)

    if stop_df.empty:
        stop_cuts = None
        X_stop = y_stop = l_stop = None
    else:
        stop_cuts = sample_cuts(stop_df, seed=STOP_SEED)
        X_stop, y_stop, l_stop = build_cut_windows(
            stop_df,
            stop_cuts,
            features,
            scaler,
            age_denom,
        )

    best_cost = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        _train_one_epoch(model, train_loader, optimizer)

        if stop_cuts is None:
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            continue

        preds = _predict_model(model, X_stop, l_stop)
        cost = asymmetric_cost(y_stop, preds, c_late=COST_RATIO)

        if cost < best_cost:
            best_cost = float(cost)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()

    return model, scaler, age_denom, best_epoch


def fit_full_for_epochs(
    train_df: pd.DataFrame,
    arch: str,
    config: dict,
    features: list[str],
    epochs: int,
    seed: int = FIT_SEED,
) -> tuple[nn.Module, StandardScaler, float]:
    set_seed(seed)

    epochs = max(1, int(epochs))

    age_denom = float(train_df["cycle"].max())
    scaler = fit_feature_scaler(train_df, features)

    X_train, y_train, l_train = build_train_windows(
        train_df,
        features,
        scaler,
        age_denom,
    )

    input_channels = X_train.shape[2]
    model = make_model(arch, config, input_channels, window=WINDOW)
    model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    train_loader = _make_loader(X_train, y_train, l_train, BATCH_SIZE, shuffle=True)

    for _ in range(epochs):
        _train_one_epoch(model, train_loader, optimizer)

    model.eval()
    return model, scaler, age_denom


def predict_cuts(
    model: nn.Module,
    full_df: pd.DataFrame,
    cuts: pd.DataFrame,
    features: list[str],
    scaler: StandardScaler,
    age_denom: float,
) -> np.ndarray:
    X, _, lengths = build_cut_windows(
        full_df,
        cuts,
        features,
        scaler,
        age_denom,
    )
    return _predict_model(model, X, lengths)


def select_config_for_fold(
    train_df: pd.DataFrame,
    arch: str,
    configs: list[dict],
    features: list[str],
    seed: int = FIT_SEED,
) -> tuple[dict, float, list[dict]]:
    inner_folds = group_folds(train_df, n_splits=3)
    scored = []

    for config in configs:
        costs = []

        for tr_idx, va_idx in inner_folds:
            inner_tr = train_df.iloc[tr_idx]
            inner_va = train_df.iloc[va_idx]

            model, scaler, age_denom, _ = fit_with_early_stop(
                inner_tr,
                arch,
                config,
                features,
                seed=seed,
            )

            for inner_seed in INNER_SEEDS:
                cuts = sample_cuts(inner_va, seed=inner_seed)
                preds = predict_cuts(
                    model,
                    inner_va,
                    cuts,
                    features,
                    scaler,
                    age_denom,
                )
                costs.append(
                    float(asymmetric_cost(cuts["rul"].to_numpy(), preds, c_late=COST_RATIO))
                )

            del model
            torch.cuda.empty_cache()

        mean_cost = float(np.mean(costs))
        scored.append({"config": config, "cost": mean_cost})

    best = min(scored, key=lambda item: item["cost"])
    return best["config"], best["cost"], scored
