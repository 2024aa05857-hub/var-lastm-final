"""
stress_events.py
=================
Analyse VaR behaviour during named stress windows.
"""
from __future__ import annotations

import logging

import pandas as pd

from src.classical_var import all_classical_baselines
from src.data_pipeline import load_config, load_data, PROJECT_ROOT

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger(__name__)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def analyze_event(var_estimates: pd.DataFrame, realized_returns: pd.Series,
                  event_start: str, event_end: str, event_name: str,
                  pre_days: int = 30, post_days: int = 60) -> dict:
    start = pd.Timestamp(event_start)
    end = pd.Timestamp(event_end)

    pre = var_estimates.loc[(var_estimates.index < start) &
                            (var_estimates.index >= start - pd.Timedelta(days=pre_days))]
    during = var_estimates.loc[(var_estimates.index >= start) & (var_estimates.index <= end)]
    post = var_estimates.loc[(var_estimates.index > end) &
                             (var_estimates.index <= end + pd.Timedelta(days=post_days))]
    realized_during = realized_returns.loc[(realized_returns.index >= start) &
                                           (realized_returns.index <= end)]

    summary = {
        "event": event_name, "start": str(start.date()), "end": str(end.date()),
        "trading_days": len(realized_during),
        "max_loss": f"{(-realized_during.min()):.2%}" if not realized_during.empty else "N/A",
        "cum_return": f"{((1 + realized_during).prod() - 1):.2%}" if not realized_during.empty else "N/A",
    }
    estimators = []
    for col in var_estimates.columns:
        breaches = ((-realized_during) > during[col]).sum() if not during.empty else 0
        estimators.append({
            "estimator": col,
            "avg_var_pre":   f"{pre[col].mean():.4f}"    if not pre.empty else "N/A",
            "avg_var_event": f"{during[col].mean():.4f}" if not during.empty else "N/A",
            "avg_var_post":  f"{post[col].mean():.4f}"   if not post.empty else "N/A",
            "max_var_event": f"{during[col].max():.4f}"  if not during.empty else "N/A",
            "breaches": int(breaches),
        })
    summary["estimators"] = estimators
    return summary


def run_stress_analysis() -> list[dict]:
    cfg = load_config()
    data = load_data()
    returns = data["nifty"]["Close"].pct_change().dropna()

    # Try to include LSTM if available
    var_cols = [all_classical_baselines(
        returns, confidence=cfg["var"]["confidence_levels"][0],
        window=cfg["var"]["historical_window"], ewma_lam=cfg["var"]["ewma_lambda"],
    )]
    try:
        from src.backtest import lstm_predictions
        from src.lstm_model import vol_to_var
        lstm_vol = lstm_predictions(cfg, returns, data["vix"]["Close"])
        var_cols.append(vol_to_var(lstm_vol, confidence=cfg["var"]["confidence_levels"][0]).to_frame())
        log.info("Including LSTM in stress analysis")
    except FileNotFoundError:
        log.warning("LSTM not trained yet; skipping in stress analysis")

    var_estimates = pd.concat(var_cols, axis=1)

    summaries = []
    for event in cfg["stress_events"]:
        log.info("Analyzing: %s", event["name"])
        summaries.append(analyze_event(
            var_estimates, returns,
            event_start=event["start"], event_end=event["end"], event_name=event["name"],
        ))

    print("\n" + "=" * 78)
    print(" STRESS EVENT ANALYSIS")
    print("=" * 78)
    for s in summaries:
        print(f"\n{s['event']}  ({s['start']} → {s['end']}, {s['trading_days']} days)")
        print(f"  Worst single-day loss: {s['max_loss']}    Cumulative return: {s['cum_return']}")
        for e in s["estimators"]:
            print(f"    {e['estimator']:25s}  pre={e['avg_var_pre']:>8s}  "
                  f"event={e['avg_var_event']:>8s}  post={e['avg_var_post']:>8s}  "
                  f"breaches={e['breaches']}")
    print()

    flat = []
    for s in summaries:
        for e in s["estimators"]:
            flat.append({**{k: v for k, v in s.items() if k != "estimators"}, **e})
    pd.DataFrame(flat).to_csv(OUTPUTS_DIR / "stress_events.csv", index=False)
    return summaries


if __name__ == "__main__":
    run_stress_analysis()
