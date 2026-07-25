"""
run_all.py
===========
End-to-end pipeline runner for the full project.
Produces: trained model, backtest CSVs, stress-event CSV, and figures.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.backtest import run_backtest
from src.classical_var import all_classical_baselines
from src.data_pipeline import load_config, load_data, PROJECT_ROOT
from src.stress_events import run_stress_analysis
from src.train_lstm import train_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger(__name__)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
sns.set_style("whitegrid")


# ---------------- figures ----------------
def fig_price_series(data):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    data["nifty"]["Close"].plot(ax=axes[0], color="#1F3864", linewidth=1)
    axes[0].set_title("NIFTY 50 Close")
    axes[0].set_ylabel("Index level")
    data["vix"]["Close"].plot(ax=axes[1], color="#C2535B", linewidth=1)
    axes[1].set_title("India VIX")
    axes[1].set_ylabel("VIX level")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_data_overview.png", dpi=120)
    plt.close()


def fig_returns_distribution(returns):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(returns.index, returns.values, linewidth=0.6, color="#1F3864")
    axes[0].set_title("NIFTY 50 daily returns")
    axes[0].set_ylabel("Return")
    sns.histplot(returns, bins=80, ax=axes[1], kde=True, color="#1C7293")
    axes[1].set_title("Distribution of daily returns")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_returns_distribution.png", dpi=120)
    plt.close()


def fig_classical_baselines(returns, cfg):
    var99 = all_classical_baselines(returns, confidence=0.99,
                                     window=cfg["var"]["historical_window"],
                                     ewma_lam=cfg["var"]["ewma_lambda"])
    plt.figure(figsize=(11, 4.5))
    sub = var99.dropna()
    sub = sub.loc[sub.index >= (sub.index[-1] - pd.DateOffset(years=3))]
    for c in sub.columns:
        plt.plot(sub.index, sub[c], label=c, linewidth=1.0)
    plt.title("99% VaR estimates — three classical baselines (last 3 years)")
    plt.ylabel("VaR (loss as fraction of NAV)")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_classical_baselines.png", dpi=120)
    plt.close()
    return var99


def fig_training_curve():
    csv = OUTPUTS_DIR / "training_history.csv"
    if not csv.exists():
        return
    hist = pd.read_csv(csv)
    plt.figure(figsize=(8, 4))
    plt.plot(hist["epoch"], hist["train_loss"], label="Train MSE", marker="o", color="#1F3864")
    plt.plot(hist["epoch"], hist["val_loss"], label="Validation MSE", marker="o", color="#C2535B")
    plt.title("LSTM training curve")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_lstm_training.png", dpi=120)
    plt.close()


def fig_backtest_series():
    csv = OUTPUTS_DIR / "backtest_series_99.csv"
    if not csv.exists():
        return
    df = pd.read_csv(csv, parse_dates=[0], index_col=0)
    fig, ax = plt.subplots(figsize=(11, 5))
    for c in df.columns:
        if c.startswith(("hist", "param", "es", "lstm")):
            ax.plot(df.index, df[c], label=c, linewidth=1)
    ax.bar(df.index, df["realized_loss"].clip(lower=0),
           color="#9EB3C2", alpha=0.6, label="Realized loss")
    ax.set_title("99% VaR estimates vs realized loss — test window")
    ax.legend(loc="upper right", ncols=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_backtest_99.png", dpi=120)
    plt.close()


def fig_breach_summary():
    csv = OUTPUTS_DIR / "backtest_results_99.csv"
    if not csv.exists():
        return
    df = pd.read_csv(csv)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    breach_rates = df["Breach Rate"].str.rstrip("%").astype(float)
    ax.bar(df["Estimator"], breach_rates, color="#1F3864", alpha=0.85)
    ax.axhline(1.0, color="#C2535B", linestyle="--", label="Target 1%")
    ax.set_title("Observed breach rates at 99% VaR (target = 1%)")
    ax.set_ylabel("Breach rate (%)")
    ax.legend()
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_breach_rates.png", dpi=120)
    plt.close()


# ---------------- main runner ----------------
def main():
    cfg = load_config()
    log.info("=" * 70)
    log.info("STEP 1 / 5  —  Load data")
    log.info("=" * 70)
    data = load_data()
    log.info("NIFTY: %d days | VIX: %d days | Constituents: %d",
             len(data["nifty"]), len(data["vix"]), data["constituents"].shape[1])
    fig_price_series(data)
    returns = data["nifty"]["Close"].pct_change().dropna()
    fig_returns_distribution(returns)

    log.info("=" * 70)
    log.info("STEP 2 / 5  —  Classical baselines")
    log.info("=" * 70)
    fig_classical_baselines(returns, cfg)

    log.info("=" * 70)
    log.info("STEP 3 / 5  —  Train LSTM")
    log.info("=" * 70)
    train_info = train_model()
    fig_training_curve()

    log.info("=" * 70)
    log.info("STEP 4 / 5  —  Backtest")
    log.info("=" * 70)
    run_backtest(0.99)
    run_backtest(0.95)
    fig_backtest_series()
    fig_breach_summary()

    log.info("=" * 70)
    log.info("STEP 5 / 5  —  Stress events")
    log.info("=" * 70)
    run_stress_analysis()

    log.info("DONE.  Figures saved to %s, results to %s", FIG_DIR, OUTPUTS_DIR)
    log.info("Training summary: %s", train_info)


if __name__ == "__main__":
    main()
