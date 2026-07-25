"""
comparison.py
==============
Single source of truth for the LSTM-vs-classical comparison, including the
Phase-3 refinements (validation-set calibration + LSTM/EWMA ensemble).

All calibration is fit ONLY on the 2023 validation window; the 2024-2025 test
window is untouched until final evaluation. This module is imported by both the
dashboard (comparison view) and the video/report generators so every artefact
shows identical, reproducible numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import stats

from src.backtest import backtest_estimator, lstm_predictions
from src.classical_var import all_classical_baselines, ewma_volatility
from src.data_pipeline import load_config, load_data


@dataclass
class Row:
    name: str
    label: str
    kind: str            # "classical" | "lstm"
    breaches: int
    breach_rate: float
    expected: float
    avg_var: float
    kupiec_p: float
    christ_p: float
    passes: bool


def _calibration_factor(losses, sigma, confidence):
    z = stats.norm.ppf(confidence)
    ratio = (losses / sigma).replace([np.inf, -np.inf], np.nan).dropna()
    return float(np.quantile(ratio, confidence) / z)


def compute(confidence: float = 0.99):
    """Returns (rows, series, meta) for the given confidence level."""
    cfg = load_config()
    data = load_data()
    returns = data["nifty"]["Close"].pct_change().dropna()
    vix = data["vix"]["Close"]
    z = stats.norm.ppf(confidence)

    val_start = pd.Timestamp(cfg["training"]["train_end_date"]) + pd.Timedelta(days=1)
    val_end = pd.Timestamp(cfg["training"]["val_end_date"])
    test_start = pd.Timestamp(cfg["backtest"]["start_date"])
    test_end = pd.Timestamp(cfg["backtest"]["end_date"])

    sigma_lstm = lstm_predictions(cfg, returns, vix)
    sigma_ewma = ewma_volatility(returns, cfg["var"]["ewma_lambda"]).shift(1)
    losses = -returns

    # --- calibrate on validation only
    m_val = (sigma_lstm.index >= val_start) & (sigma_lstm.index <= val_end)
    k = _calibration_factor(losses.reindex(sigma_lstm.index)[m_val], sigma_lstm[m_val], confidence)

    # --- ensemble weight on validation only
    target = 1.0 - confidence
    cval = sigma_lstm[m_val].index.intersection(sigma_ewma.dropna().index)
    lv = losses.reindex(cval)
    best_w, best_gap = 0.5, 9e9
    for w in np.arange(0.0, 1.01, 0.1):
        sig = w * k * sigma_lstm.reindex(cval) + (1 - w) * sigma_ewma.reindex(cval)
        gap = abs(float((lv > z * sig).mean()) - target)
        if gap < best_gap:
            best_gap, best_w = gap, float(w)

    # --- test window
    idx = sigma_lstm.index[(sigma_lstm.index >= test_start) & (sigma_lstm.index <= test_end)]
    r_test = returns.reindex(idx)
    baselines = all_classical_baselines(
        returns, confidence=confidence,
        window=cfg["var"]["historical_window"], ewma_lam=cfg["var"]["ewma_lambda"],
    ).reindex(idx)

    series = {
        "Historical VaR": baselines.iloc[:, 0],
        "Parametric-EWMA": baselines.iloc[:, 1],
        "Expected Shortfall": baselines.iloc[:, 2],
        "LSTM (baseline)": z * sigma_lstm.reindex(idx),
        "LSTM (calibrated)": z * k * sigma_lstm.reindex(idx),
        "LSTM+EWMA (ensemble)": z * (best_w * k * sigma_lstm.reindex(idx)
                                     + (1 - best_w) * sigma_ewma.reindex(idx)),
    }
    kinds = {"Historical VaR": "classical", "Parametric-EWMA": "classical",
             "Expected Shortfall": "classical", "LSTM (baseline)": "lstm",
             "LSTM (calibrated)": "lstm", "LSTM+EWMA (ensemble)": "lstm"}

    rows = []
    for name, s in series.items():
        br = backtest_estimator(s.rename(name), r_test, confidence, name=name)
        rows.append(Row(
            name=name, label=name, kind=kinds[name],
            breaches=br.n_breaches, breach_rate=br.breach_rate, expected=br.expected_rate,
            avg_var=br.avg_var, kupiec_p=br.kupiec_pvalue, christ_p=br.christoffersen_joint_pvalue,
            passes=(br.kupiec_pass and br.christoffersen_pass),
        ))

    meta = {"confidence": confidence, "k": round(k, 4), "w": round(best_w, 2),
            "n_test": len(idx), "test_start": str(test_start.date()), "test_end": str(test_end.date())}
    return rows, series, r_test, meta


def improvement_summary(rows):
    """Human-readable, HONEST summary of what the refinements achieved."""
    by = {r.name: r for r in rows}
    base = by.get("LSTM (baseline)")
    cal = by.get("LSTM (calibrated)")
    ens = by.get("LSTM+EWMA (ensemble)")
    passing = [r for r in rows if r.passes]
    best_classical = min([r for r in rows if r.kind == "classical" and r.passes],
                         key=lambda r: r.avg_var, default=None)

    lines = []
    if base and cal:
        drop = (base.avg_var - cal.avg_var) / base.avg_var * 100
        lines.append(f"Calibration reduced average LSTM VaR by {drop:.0f}% "
                     f"({base.avg_var:.2%} → {cal.avg_var:.2%} of NAV).")
    # does any LSTM variant pass AND beat best classical on capital?
    lstm_pass = [r for r in rows if r.kind == "lstm" and r.passes]
    verdict = "framework"
    if lstm_pass and best_classical:
        best_lstm = min(lstm_pass, key=lambda r: r.avg_var)
        if best_lstm.avg_var < best_classical.avg_var:
            verdict = "win"
            lines.append(f"{best_lstm.name} PASSES both tests AND is more capital-efficient "
                         f"than the best classical method ({best_lstm.avg_var:.2%} vs "
                         f"{best_classical.avg_var:.2%}).")
        else:
            verdict = "tie"
            lines.append(f"{best_lstm.name} PASSES both coverage tests — competitive with "
                         f"classical methods.")
    else:
        lines.append("On this dataset the LSTM variants remain over-conservative and do not yet "
                     "pass the coverage tests; the classical baselines remain the benchmark.")
    return verdict, lines


if __name__ == "__main__":
    for c in (0.99, 0.95):
        rows, series, r_test, meta = compute(c)
        print(f"\n=== {int(c*100)}% VaR · test {meta['test_start']}→{meta['test_end']} "
              f"({meta['n_test']} days) · k={meta['k']} w={meta['w']} ===")
        print(f"{'Estimator':22s} {'Breaches':>8s} {'Rate':>7s} {'AvgVaR':>8s} {'Kupiec':>7s} {'Christ':>7s}  Verdict")
        for r in rows:
            v = "PASS" if r.passes else "FAIL"
            print(f"{r.label:22s} {r.breaches:>8d} {r.breach_rate:>6.2%} {r.avg_var:>7.2%} "
                  f"{r.kupiec_p:>7.3f} {r.christ_p:>7.3f}  {v}")
        verdict, lines = improvement_summary(rows)
        print(f"\nVERDICT: {verdict}")
        for l in lines:
            print("  •", l)
