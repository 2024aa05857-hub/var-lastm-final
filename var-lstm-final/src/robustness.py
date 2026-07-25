"""
robustness.py
==============
Extends the LSTM-vs-classical comparison across:
  1. Multiple portfolio types (equal-weight, market-cap-weight, sector-tilted)
  2. Multiple time sub-periods within the test window (quarterly)

This module makes NO assumption about the outcome. It reports whatever the
data shows -- including cases where the blended approach does not hold up.
That honesty is the point: a robustness check that can only produce "pass"
is not a robustness check.

Methodology: the LSTM forecasts NIFTY-50-level (market-wide) volatility using
NIFTY 50 returns + India VIX. For a specific portfolio, this market-wide LSTM
signal is blended with the PORTFOLIO'S OWN EWMA volatility (not NIFTY's),
using the same calibration factor k and ensemble weight w already fit on
2023 validation data for the index. This is a reasonable and transparent
construction: k and w are not re-fit per portfolio (that would be overfitting
to the test set); only the EWMA component is portfolio-specific.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.backtest import backtest_estimator, lstm_predictions
from src.classical_var import all_classical_baselines, ewma_volatility
from src.comparison import _calibration_factor
from src.data_pipeline import load_config, load_data
from src.portfolios import generate_portfolios


def _fit_k_w_on_validation(cfg, returns, vix, confidence):
    """Re-derive k (calibration) and w (ensemble weight) on validation only,
    exactly as comparison.py does for the index. Reused here so portfolio and
    period tests use parameters honestly fit without seeing test data."""
    z = stats.norm.ppf(confidence)
    val_start = pd.Timestamp(cfg["training"]["train_end_date"]) + pd.Timedelta(days=1)
    val_end = pd.Timestamp(cfg["training"]["val_end_date"])

    sigma_lstm = lstm_predictions(cfg, returns, vix)
    sigma_ewma = ewma_volatility(returns, cfg["var"]["ewma_lambda"]).shift(1)
    losses = -returns

    m_val = (sigma_lstm.index >= val_start) & (sigma_lstm.index <= val_end)
    k = _calibration_factor(losses.reindex(sigma_lstm.index)[m_val], sigma_lstm[m_val], confidence)

    target = 1.0 - confidence
    cval = sigma_lstm[m_val].index.intersection(sigma_ewma.dropna().index)
    lv = losses.reindex(cval)
    best_w, best_gap = 0.5, 9e9
    for w in np.arange(0.0, 1.01, 0.1):
        sig = w * k * sigma_lstm.reindex(cval) + (1 - w) * sigma_ewma.reindex(cval)
        gap = abs(float((lv > z * sig).mean()) - target)
        if gap < best_gap:
            best_gap, best_w = gap, float(w)
    return sigma_lstm, k, best_w


def portfolio_robustness(confidence: float = 0.99) -> pd.DataFrame:
    """Runs the LSTM-vs-classical-vs-blend comparison on each of the 9
    synthetic portfolios (3 weighting schemes), on the same test window."""
    cfg = load_config()
    data = load_data()
    index_returns = data["nifty"]["Close"].pct_change().dropna()
    vix = data["vix"]["Close"]
    prices = data["constituents"]

    sigma_lstm, k, w = _fit_k_w_on_validation(cfg, index_returns, vix, confidence)
    z = stats.norm.ppf(confidence)

    test_start = pd.Timestamp(cfg["backtest"]["start_date"])
    test_end = pd.Timestamp(cfg["backtest"]["end_date"])

    portfolios = generate_portfolios(prices, cfg, seed=42)
    rows = []
    for p in portfolios:
        p_returns = p.returns(prices).dropna()
        p_ewma = ewma_volatility(p_returns, cfg["var"]["ewma_lambda"]).shift(1)
        idx = p_returns.index[(p_returns.index >= test_start) & (p_returns.index <= test_end)]
        idx = idx.intersection(sigma_lstm.index).intersection(p_ewma.dropna().index)
        if len(idx) < 30:
            continue

        r_test = p_returns.reindex(idx)
        blend_var = z * (w * k * sigma_lstm.reindex(idx) + (1 - w) * p_ewma.reindex(idx))
        classical_ewma_var = z * p_ewma.reindex(idx)

        br_blend = backtest_estimator(blend_var.rename("blend"), r_test, confidence, name="blend")
        br_classical = backtest_estimator(classical_ewma_var.rename("ewma"), r_test, confidence, name="ewma")

        rows.append({
            "Portfolio": p.name, "Scheme": p.scheme, "N days": len(idx),
            "Classical EWMA avg VaR": f"{br_classical.avg_var:.2%}",
            "Classical PASS": br_classical.kupiec_pass and br_classical.christoffersen_pass,
            "Blended avg VaR": f"{br_blend.avg_var:.2%}",
            "Blended breaches": br_blend.n_breaches,
            "Blended Kupiec p": f"{br_blend.kupiec_pvalue:.3f}",
            "Blended Christ p": f"{br_blend.christoffersen_joint_pvalue:.3f}",
            "Blended PASS": br_blend.kupiec_pass and br_blend.christoffersen_pass,
            "Blend <= Classical capital": br_blend.avg_var <= br_classical.avg_var,
        })
    return pd.DataFrame(rows)


def period_robustness(confidence: float = 0.99, n_periods: int = 4) -> pd.DataFrame:
    """Splits the test window into n_periods equal sub-periods and re-evaluates
    the blend vs the best classical method in each, using the SAME k, w fit
    once on 2023 validation (not re-fit per period -- that would be cheating)."""
    cfg = load_config()
    data = load_data()
    returns = data["nifty"]["Close"].pct_change().dropna()
    vix = data["vix"]["Close"]
    z = stats.norm.ppf(confidence)

    sigma_lstm, k, w = _fit_k_w_on_validation(cfg, returns, vix, confidence)
    sigma_ewma = ewma_volatility(returns, cfg["var"]["ewma_lambda"]).shift(1)

    test_start = pd.Timestamp(cfg["backtest"]["start_date"])
    test_end = pd.Timestamp(cfg["backtest"]["end_date"])
    idx_full = sigma_lstm.index[(sigma_lstm.index >= test_start) & (sigma_lstm.index <= test_end)]
    boundaries = pd.date_range(test_start, test_end, periods=n_periods + 1)

    baselines_full = all_classical_baselines(
        returns, confidence=confidence,
        window=cfg["var"]["historical_window"], ewma_lam=cfg["var"]["ewma_lambda"],
    )

    rows = []
    for i in range(n_periods):
        p_start, p_end = boundaries[i], boundaries[i + 1]
        idx = idx_full[(idx_full >= p_start) & (idx_full < p_end if i < n_periods - 1 else idx_full <= p_end)]
        if len(idx) < 15:
            continue
        r_sub = returns.reindex(idx)
        blend_var = z * (w * k * sigma_lstm.reindex(idx) + (1 - w) * sigma_ewma.reindex(idx))

        best_classical_col, best_classical_avg = None, 9e9
        best_classical_br = None
        for col in baselines_full.columns:
            s = baselines_full[col].reindex(idx).dropna()
            if len(s) < 10:
                continue
            br = backtest_estimator(s, r_sub, confidence, name=col)
            if br.kupiec_pass and br.christoffersen_pass and br.avg_var < best_classical_avg:
                best_classical_avg, best_classical_col, best_classical_br = br.avg_var, col, br
        if best_classical_br is None:
            for col in baselines_full.columns:
                s = baselines_full[col].reindex(idx).dropna()
                if len(s) < 10:
                    continue
                br = backtest_estimator(s, r_sub, confidence, name=col)
                if br.avg_var < best_classical_avg:
                    best_classical_avg, best_classical_col, best_classical_br = br.avg_var, col, br

        br_blend = backtest_estimator(blend_var.rename("blend"), r_sub, confidence, name="blend")
        rows.append({
            "Period": f"{p_start.date()} -> {p_end.date()}", "N days": len(idx),
            "Best classical": best_classical_col,
            "Best classical avg VaR": f"{best_classical_avg:.2%}",
            "Blended avg VaR": f"{br_blend.avg_var:.2%}",
            "Blended breaches": br_blend.n_breaches,
            "Blended PASS": br_blend.kupiec_pass and br_blend.christoffersen_pass,
            "Blend <= Classical capital": br_blend.avg_var <= best_classical_avg,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("=" * 100)
    print("ROBUSTNESS CHECK 1: across 9 synthetic portfolios (3 weighting schemes)")
    print("=" * 100)
    pdf = portfolio_robustness(0.99)
    print(pdf.to_string(index=False))
    print(f"\nPortfolios where blend PASSES: {pdf['Blended PASS'].sum()} / {len(pdf)}")
    print(f"Portfolios where blend uses <= capital than classical EWMA: "
          f"{pdf['Blend <= Classical capital'].sum()} / {len(pdf)}")
    pdf.to_csv("outputs/robustness_portfolios.csv", index=False)

    print("\n" + "=" * 100)
    print("ROBUSTNESS CHECK 2: across time sub-periods of the test window")
    print("=" * 100)
    tdf = period_robustness(0.99, n_periods=4)
    print(tdf.to_string(index=False))
    print(f"\nPeriods where blend PASSES: {tdf['Blended PASS'].sum()} / {len(tdf)}")
    print(f"Periods where blend uses <= capital than best classical: "
          f"{tdf['Blend <= Classical capital'].sum()} / {len(tdf)}")
    tdf.to_csv("outputs/robustness_periods.csv", index=False)
