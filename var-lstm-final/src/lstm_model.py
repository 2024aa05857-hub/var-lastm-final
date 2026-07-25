"""
lstm_model.py
==============
LSTM for one-day-ahead volatility forecasting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_features(returns: pd.Series, vix: pd.Series, feature_names: List[str]) -> pd.DataFrame:
    """Six features per day: returns, abs returns, two realized vols, VIX, VIX change."""
    df = pd.DataFrame(index=returns.index)
    df["return"] = returns
    df["abs_return"] = returns.abs()
    df["realized_vol_5d"] = returns.rolling(5).std()
    df["realized_vol_22d"] = returns.rolling(22).std()
    vix_aligned = vix.reindex(returns.index).ffill()
    df["vix"] = vix_aligned
    df["vix_change"] = vix_aligned.pct_change()
    return df[feature_names].dropna()


def build_target(returns: pd.Series, horizon_days: int = 1) -> pd.Series:
    """Target = absolute return at t+horizon, a proxy for realized volatility."""
    return returns.shift(-horizon_days).abs().rename("target_vol")


class SequenceDataset(Dataset):
    """Wraps features/target into (sequence, scalar) pairs."""

    def __init__(self, features: pd.DataFrame, target: pd.Series, sequence_length: int):
        common = features.index.intersection(target.index)
        self.features = features.loc[common].values.astype(np.float32)
        self.target = target.loc[common].values.astype(np.float32)
        self.dates = common
        self.seq_len = sequence_length

    def __len__(self) -> int:
        return max(0, len(self.features) - self.seq_len)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx: idx + self.seq_len]
        y = self.target[idx + self.seq_len - 1]
        return torch.from_numpy(x), torch.tensor(y)


@dataclass
class StandardScaler:
    mean_: np.ndarray | None = None
    std_:  np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_


class VolatilityLSTM(nn.Module):
    """Small 2-layer LSTM, ~14k params. Softplus output ensures σ > 0."""

    def __init__(self, input_size: int, hidden_size: int = 32,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0, batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)
        self.activation = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.activation(self.head(last).squeeze(-1))


def vol_to_var(predicted_vol: pd.Series, confidence: float = 0.99) -> pd.Series:
    """VaR = z × σ̂  (standard parametric conversion under Normal assumption)."""
    from scipy import stats
    z = stats.norm.ppf(confidence)
    return (z * predicted_vol).rename(f"lstm_var_{int(confidence * 100)}")


def vol_to_es(predicted_vol: pd.Series, confidence: float = 0.99) -> pd.Series:
    """Expected Shortfall under Normal: ES = (φ(z) / α) × σ̂."""
    from scipy import stats
    z = stats.norm.ppf(confidence)
    alpha = 1 - confidence
    multiplier = stats.norm.pdf(z) / alpha
    return (multiplier * predicted_vol).rename(f"lstm_es_{int(confidence * 100)}")
