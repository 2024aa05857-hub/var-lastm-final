"""
backtest.py
============
Walk-forward backtesting with Kupiec POF and Christoffersen tests.
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.classical_var import all_classical_baselines
from src.data_pipeline import load_config, load_data, PROJECT_ROOT
from src.lstm_model import (
    SequenceDataset, VolatilityLSTM, build_features, build_target, vol_to_var, vol_to_es,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger(__name__)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


@dataclass
class BacktestResult:
    name: str
    n_obs: int
    n_breaches: int
    breach_rate: float
    expected_rate: float
    avg_var: float
    kupiec_stat: float
    kupiec_pvalue: float
    kupiec_pass: bool
    christoffersen_ind_pvalue: float
    christoffersen_joint_stat: float
    christoffersen_joint_pvalue: float
    christoffersen_pass: bool


def kupiec_test(breaches: np.ndarray, confidence: float = 0.99) -> tuple[float, float]:
    """Kupiec POF likelihood ratio test."""
    n = len(breaches)
    x = int(breaches.sum())
    p = 1.0 - confidence
    if x == 0 or x == n:
        return float("inf"), 0.0
    p_hat = x / n
    log_l_null = x * np.log(p) + (n - x) * np.log(1 - p)
    log_l_alt = x * np.log(p_hat) + (n - x) * np.log(1 - p_hat)
    lr = -2.0 * (log_l_null - log_l_alt)
    return float(lr), float(1.0 - stats.chi2.cdf(lr, df=1))


def christoffersen_test(breaches: np.ndarray, confidence: float = 0.99
                        ) -> tuple[float, float, float, float]:
    """Returns (LR_indep, p_indep, LR_joint, p_joint)."""
    n = len(breaches)
    if n < 2:
        return 0.0, 1.0, 0.0, 1.0
    n00 = n01 = n10 = n11 = 0
    for prev, curr in zip(breaches[:-1], breaches[1:]):
        if prev == 0 and curr == 0: n00 += 1
        elif prev == 0 and curr == 1: n01 += 1
        elif prev == 1 and curr == 0: n10 += 1
        elif prev == 1 and curr == 1: n11 += 1
    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    pi = (n01 + n11) / max(1, n00 + n01 + n10 + n11)
    if pi <= 0 or pi >= 1 or pi01 >= 1 or pi11 >= 1:
        lr_ind = 0.0
    else:
        ll_null = (n00 + n10) * np.log(1 - pi) + (n01 + n11) * np.log(pi)
        ll_alt = ((n00 * np.log(1 - pi01) if pi01 < 1 else 0)
                  + (n01 * np.log(pi01) if pi01 > 0 else 0)
                  + (n10 * np.log(1 - pi11) if pi11 < 1 else 0)
                  + (n11 * np.log(pi11) if pi11 > 0 else 0))
        lr_ind = -2.0 * (ll_null - ll_alt)
    p_ind = 1.0 - stats.chi2.cdf(lr_ind, df=1)
    lr_kupiec, _ = kupiec_test(breaches, confidence)
    lr_joint = lr_kupiec + lr_ind
    p_joint = 1.0 - stats.chi2.cdf(lr_joint, df=2)
    return float(lr_ind), float(p_ind), float(lr_joint), float(p_joint)


def backtest_estimator(var_series: pd.Series, realized_returns: pd.Series,
                       confidence: float = 0.99, name: str = "estimator",
                       significance: float = 0.05) -> BacktestResult:
    df = pd.concat([var_series.rename("var"), realized_returns.rename("ret")], axis=1).dropna()
    losses = -df["ret"].values
    var_vals = df["var"].values
    breaches = (losses > var_vals).astype(int)

    n = len(breaches)
    n_breach = int(breaches.sum())
    expected = 1.0 - confidence
    kupiec_stat, kupiec_p = kupiec_test(breaches, confidence)
    _, ind_p, joint_stat, joint_p = christoffersen_test(breaches, confidence)
    return BacktestResult(
        name=name, n_obs=n, n_breaches=n_breach,
        breach_rate=(n_breach / n) if n else 0.0, expected_rate=expected,
        avg_var=float(np.mean(var_vals)),
        kupiec_stat=kupiec_stat, kupiec_pvalue=kupiec_p, kupiec_pass=kupiec_p > significance,
        christoffersen_ind_pvalue=ind_p,
        christoffersen_joint_stat=joint_stat, christoffersen_joint_pvalue=joint_p,
        christoffersen_pass=joint_p > significance,
    )


def results_to_df(results: list[BacktestResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "Estimator": r.name, "Obs": r.n_obs, "Breaches": r.n_breaches,
            "Breach Rate": f"{r.breach_rate:.2%}", "Expected Rate": f"{r.expected_rate:.2%}",
            "Avg VaR": f"{r.avg_var:.4f}",
            "Kupiec p": f"{r.kupiec_pvalue:.3f}", "Kupiec": "PASS" if r.kupiec_pass else "FAIL",
            "Christoffersen p": f"{r.christoffersen_joint_pvalue:.3f}",
            "Christoffersen": "PASS" if r.christoffersen_pass else "FAIL",
        })
    return pd.DataFrame(rows)


def lstm_predictions(cfg: dict, returns: pd.Series, vix: pd.Series) -> pd.Series:
    """Run trained LSTM over the full feature series, return predicted volatility."""
    model_path = OUTPUTS_DIR / "lstm_model.pt"
    scaler_path = OUTPUTS_DIR / "scaler.pkl"
    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError("Train the LSTM first: python -m src.train_lstm")

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    features = build_features(returns, vix, cfg["lstm"]["features"])
    target = build_target(returns, horizon_days=1)
    features = pd.DataFrame(scaler.transform(features.values),
                            index=features.index, columns=features.columns)

    seq_len = cfg["lstm"]["sequence_length"]
    ds = SequenceDataset(features, target, seq_len)

    model = VolatilityLSTM(
        input_size=len(cfg["lstm"]["features"]),
        hidden_size=cfg["lstm"]["hidden_size"],
        num_layers=cfg["lstm"]["num_layers"],
        dropout=cfg["lstm"]["dropout"],
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    preds, dates = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            x, _ = ds[i]
            preds.append(model(x.unsqueeze(0)).item())
            dates.append(ds.dates[i + seq_len - 1])
    return pd.Series(preds, index=pd.DatetimeIndex(dates), name="lstm_vol")


def run_backtest(confidence: float = 0.99) -> pd.DataFrame:
    cfg = load_config()
    data = load_data()
    returns = data["nifty"]["Close"].pct_change().dropna()
    vix = data["vix"]["Close"]

    log.info("Computing classical baselines ...")
    baselines = all_classical_baselines(
        returns, confidence=confidence,
        window=cfg["var"]["historical_window"], ewma_lam=cfg["var"]["ewma_lambda"],
    )

    log.info("Running LSTM ...")
    lstm_vol = lstm_predictions(cfg, returns, vix)
    lstm_var = vol_to_var(lstm_vol, confidence=confidence)

    all_var = pd.concat([baselines, lstm_var], axis=1)

    test_start = pd.Timestamp(cfg["backtest"]["start_date"])
    test_end = pd.Timestamp(cfg["backtest"]["end_date"])
    all_var = all_var.loc[(all_var.index >= test_start) & (all_var.index <= test_end)]
    realized = returns.loc[(returns.index >= test_start) & (returns.index <= test_end)]

    log.info("Backtesting on %d test days ...", len(realized))
    results = []
    for col in all_var.columns:
        results.append(backtest_estimator(all_var[col], realized, confidence=confidence, name=col))

    table = results_to_df(results)
    out_path = OUTPUTS_DIR / f"backtest_results_{int(confidence * 100)}.csv"
    table.to_csv(out_path, index=False)
    log.info("Saved %s", out_path)
    print("\n" + table.to_string(index=False) + "\n")

    # Also save full time series for plots
    full = all_var.copy()
    full["realized_return"] = realized.reindex(full.index)
    full["realized_loss"] = -full["realized_return"]
    full.to_csv(OUTPUTS_DIR / f"backtest_series_{int(confidence * 100)}.csv")

    return table


if __name__ == "__main__":
    run_backtest(0.99)
    run_backtest(0.95)
