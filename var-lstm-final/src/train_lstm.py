"""
train_lstm.py
==============
Trains the LSTM volatility forecaster end-to-end and saves the model + scaler.
"""
from __future__ import annotations

import logging
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data_pipeline import load_config, load_data, PROJECT_ROOT
from src.lstm_model import (
    SequenceDataset, StandardScaler, VolatilityLSTM,
    build_features, build_target, set_seed,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger(__name__)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


def _slice(df, start, end):
    if start:
        df = df.loc[df.index >= pd.Timestamp(start)]
    if end:
        df = df.loc[df.index <= pd.Timestamp(end)]
    return df


def train_model() -> dict:
    cfg = load_config()
    set_seed(cfg["training"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s", device)

    data = load_data()
    returns = data["nifty"]["Close"].pct_change().dropna()
    vix = data["vix"]["Close"]

    features_full = build_features(returns, vix, cfg["lstm"]["features"])
    target_full = build_target(returns, horizon_days=1)

    train_features = _slice(features_full, None, cfg["training"]["train_end_date"])
    val_features = _slice(features_full, cfg["training"]["train_end_date"], cfg["training"]["val_end_date"])
    test_features = _slice(features_full, cfg["training"]["val_end_date"], None)
    log.info("Train: %d | Val: %d | Test: %d", len(train_features), len(val_features), len(test_features))

    scaler = StandardScaler().fit(train_features.values)
    train_features = pd.DataFrame(scaler.transform(train_features.values),
                                  index=train_features.index, columns=train_features.columns)
    val_features = pd.DataFrame(scaler.transform(val_features.values),
                                index=val_features.index, columns=val_features.columns)
    test_features = pd.DataFrame(scaler.transform(test_features.values),
                                 index=test_features.index, columns=test_features.columns)

    seq_len = cfg["lstm"]["sequence_length"]
    train_ds = SequenceDataset(train_features, target_full, seq_len)
    val_ds = SequenceDataset(val_features, target_full, seq_len)
    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False)

    model = VolatilityLSTM(
        input_size=len(cfg["lstm"]["features"]),
        hidden_size=cfg["lstm"]["hidden_size"],
        num_layers=cfg["lstm"]["num_layers"],
        dropout=cfg["lstm"]["dropout"],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("Model parameters: %s", f"{n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    patience = cfg["training"]["early_stopping_patience"]
    history = []

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        # train
        model.train()
        train_losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        train_loss = float(np.mean(train_losses)) if train_losses else 0.0

        # val
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_losses.append(loss_fn(model(x), y).item())
        val_loss = float(np.mean(val_losses)) if val_losses else 0.0

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        log.info("Epoch %2d | train MSE %.6f | val MSE %.6f", epoch, train_loss, val_loss)

        if val_loss < best_val - 1e-7:
            best_val, bad_epochs = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log.info("Early stopping at epoch %d", epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    log.info("Best val MSE: %.6f", best_val)

    torch.save(model.state_dict(), OUTPUTS_DIR / "lstm_model.pt")
    with open(OUTPUTS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    pd.DataFrame(history).to_csv(OUTPUTS_DIR / "training_history.csv", index=False)

    return {"best_val_mse": best_val, "n_params": n_params, "epochs_run": len(history)}


if __name__ == "__main__":
    train_model()
