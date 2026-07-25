"""
refinements.py
===============
Phase 3 refinements for the LSTM VaR estimator.

1. Validation-set calibration: a single scale factor k is fitted on the 2023
   validation window so that the 99% VaR breach rate on validation matches 1%.
   (Analogous to Platt scaling — fitted strictly on validation, never on test.)
2. LSTM + EWMA ensemble: sigma_mix = w * k*sigma_lstm + (1-w) * sigma_ewma,
   with w chosen on validation.
3. Everything is evaluated ONCE on the untouched 2024-2025 test window and
   reported alongside the baselines, including a capital-efficiency metric.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

from src.backtest import backtest_estimator, lstm_predictions, results_to_df
from src.classical_var import all_classical_baselines, ewma_volatility
from src.data_pipeline import PROJECT_ROOT, load_config, load_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger(__name__)
OUTPUTS = PROJECT_ROOT / "outputs"


def calibration_factor(losses: pd.Series, sigma: pd.Series, confidence: float) -> float:
    """k such that VaR = z*k*sigma achieves the target breach rate on this window.

    k = Q_{confidence}(loss_t / sigma_t) / z   (empirical quantile of the
    loss-to-predicted-sigma ratio, divided by the Normal z).
    """
    z = stats.norm.ppf(confidence)
    ratio = (losses / sigma).dropna()
    return float(np.quantile(ratio, confidence) / z)


def run(confidence: float = 0.99) -> pd.DataFrame:
    cfg = load_config()
    data = load_data()
    returns = data["nifty"]["Close"].pct_change().dropna()
    vix = data["vix"]["Close"]
    z = stats.norm.ppf(confidence)

    # windows
    val_start = pd.Timestamp(cfg["training"]["train_end_date"]) + pd.Timedelta(days=1)
    val_end = pd.Timestamp(cfg["training"]["val_end_date"])
    test_start = pd.Timestamp(cfg["backtest"]["start_date"])
    test_end = pd.Timestamp(cfg["backtest"]["end_date"])

    # predictions & vol series over the full sample
    sigma_lstm = lstm_predictions(cfg, returns, vix)
    sigma_ewma = ewma_volatility(returns, cfg["var"]["ewma_lambda"]).shift(1)
    losses = -returns

    # ---- 1. calibrate on VALIDATION only
    mask_val = (sigma_lstm.index >= val_start) & (sigma_lstm.index <= val_end)
    k = calibration_factor(losses.reindex(sigma_lstm.index)[mask_val], sigma_lstm[mask_val], confidence)
    log.info("Calibration factor k (fit on 2023 validation): %.4f", k)

    # ---- 2. ensemble weight chosen on VALIDATION
    target = 1.0 - confidence
    best_w, best_gap = None, 9e9
    common_val = sigma_lstm[mask_val].index.intersection(sigma_ewma.dropna().index)
    lv = losses.reindex(common_val)
    for w in np.arange(0.0, 1.01, 0.1):
        sig = w * k * sigma_lstm.reindex(common_val) + (1 - w) * sigma_ewma.reindex(common_val)
        rate = float((lv > z * sig).mean())
        gap = abs(rate - target)
        if gap < best_gap:
            best_gap, best_w = gap, float(w)
    log.info("Ensemble weight w (fit on validation): %.1f (val breach-rate gap %.4f)", best_w, best_gap)

    # ---- 3. single evaluation on TEST
    idx_test = sigma_lstm.index[(sigma_lstm.index >= test_start) & (sigma_lstm.index <= test_end)]
    r_test = returns.reindex(idx_test)

    variants = {
        "lstm_baseline": z * sigma_lstm.reindex(idx_test),
        "lstm_calibrated": z * k * sigma_lstm.reindex(idx_test),
        "lstm_ewma_ensemble": z * (best_w * k * sigma_lstm.reindex(idx_test)
                                   + (1 - best_w) * sigma_ewma.reindex(idx_test)),
    }
    baselines = all_classical_baselines(
        returns, confidence=confidence,
        window=cfg["var"]["historical_window"], ewma_lam=cfg["var"]["ewma_lambda"],
    ).reindex(idx_test)

    results = []
    for col in baselines.columns:
        results.append(backtest_estimator(baselines[col], r_test, confidence, name=col))
    for name, var_series in variants.items():
        results.append(backtest_estimator(var_series.rename(name), r_test, confidence, name=name))

    table = results_to_df(results)

    # capital efficiency: average VaR among estimators that PASS both tests
    passing = [r for r in results if r.kupiec_pass and r.christoffersen_pass]
    if passing:
        best = min(passing, key=lambda r: r.avg_var)
        eff_lines = [f"{r.name}: avg VaR {r.avg_var:.4f}" for r in sorted(passing, key=lambda r: r.avg_var)]
        log.info("Capital efficiency among PASSING estimators (lower avg VaR = less capital locked):")
        for line in eff_lines:
            log.info("   %s", line)
        log.info("Most capital-efficient passing estimator: %s", best.name)

    out = OUTPUTS / f"refined_backtest_{int(confidence*100)}.csv"
    table.to_csv(out, index=False)
    meta = {"confidence": confidence, "calibration_k": k, "ensemble_w": best_w}
    pd.Series(meta).to_csv(OUTPUTS / f"refinement_params_{int(confidence*100)}.csv")
    print("\n" + table.to_string(index=False) + "\n")
    return table


if __name__ == "__main__":
    run(0.99)
    run(0.95)
