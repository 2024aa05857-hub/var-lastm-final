"""
dashboard.py
=============
Streamlit dashboard with four views.
Run with: streamlit run src/dashboard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classical_var import all_classical_baselines
from src.data_pipeline import load_config, load_data

try:
    from src.comparison import compute as compute_comparison, improvement_summary
    _HAS_COMPARISON = True
except Exception:
    _HAS_COMPARISON = False


st.set_page_config(page_title="Market Risk Dashboard — VaR Prediction", layout="wide")


@st.cache_data(ttl=3600, show_spinner="Loading data ...")
def cached_data():
    return load_data()


@st.cache_data(ttl=3600)
def cached_baselines(confidence: float):
    cfg = load_config()
    data = cached_data()
    returns = data["nifty"]["Close"].pct_change().dropna()
    return all_classical_baselines(
        returns, confidence=confidence,
        window=cfg["var"]["historical_window"], ewma_lam=cfg["var"]["ewma_lambda"],
    ), returns


@st.cache_data(ttl=3600)
def cached_all_series(confidence: float):
    """Classical baselines + LSTM (baseline/calibrated/ensemble), aligned on the
    comparison test window. Returns (DataFrame of VaR series, realized returns).
    Falls back to classical-only if the comparison engine or trained model is
    unavailable."""
    base, returns = cached_baselines(confidence)
    if not _HAS_COMPARISON:
        return base, returns
    try:
        rows, series, r_test, meta = compute_comparison(confidence)
    except Exception:
        return base, returns
    # rename for clean display
    disp = {
        "Historical VaR": "Historical VaR",
        "Parametric-EWMA": "Parametric-EWMA",
        "Expected Shortfall": "Expected Shortfall",
        "LSTM (baseline)": "LSTM (baseline)",
        "LSTM+EWMA (ensemble)": "LSTM+EWMA (blended)",
    }
    cols = {}
    for k, v in disp.items():
        if k in series:
            cols[v] = series[k]
    df = pd.DataFrame(cols).dropna(how="all")
    return df, r_test


st.sidebar.title("⚙️ Controls")
confidence = st.sidebar.selectbox("Confidence", [0.99, 0.95], format_func=lambda x: f"{int(x*100)}%")
_views = ["⭐ LSTM vs Classical", "1️⃣ Live VaR", "2️⃣ Historical Backtest",
          "3️⃣ Stress Event Replay", "4️⃣ Diagnostics"]
_default_idx = 0
try:  # deep-linking: /?view=0..4  (0 = comparison)
    _q = st.query_params.get("view")
    if _q is not None:
        _default_idx = max(0, min(4, int(_q)))
except Exception:
    pass
view = st.sidebar.radio("View", _views, index=_default_idx)
st.sidebar.markdown("---")
st.sidebar.caption("Real-Time Market Risk Dashboard — Rakesh Kumar (2024AA05857)")

st.title("📊 Market Risk Dashboard")
st.caption("VaR Prediction with Deep Learning · NIFTY 50 · India VIX")

baselines, nifty_returns = cached_baselines(confidence)

_view_idx = _views.index(view)

if _view_idx == 0:
    # ===== ⭐ LSTM vs Classical — headline comparison, built for filming =====
    st.header("⭐ Does Deep Learning Improve VaR?")
    st.caption("Baseline LSTM → validation-calibrated → LSTM+EWMA ensemble, benchmarked "
               "against three classical estimators on the untouched test window.")

    if not _HAS_COMPARISON:
        st.error("Comparison engine unavailable. Ensure src/comparison.py is present and the "
                 "LSTM is trained (python -m src.train_lstm).")
    else:
        try:
            rows, series, r_test, meta = compute_comparison(confidence)
        except FileNotFoundError:
            st.warning("Train the LSTM first: `python -m src.train_lstm`")
            st.stop()

        verdict, summary_lines = improvement_summary(rows)

        by = {r.name: r for r in rows}
        base = by["LSTM (baseline)"]; cal = by["LSTM (calibrated)"]
        drop = (base.avg_var - cal.avg_var) / base.avg_var * 100
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baseline LSTM avg VaR", f"{base.avg_var:.2%}", "over-conservative", delta_color="inverse")
        c2.metric("After calibration", f"{cal.avg_var:.2%}", f"-{drop:.0f}% capital", delta_color="normal")
        best_classical = min([r for r in rows if r.kind == "classical" and r.passes],
                             key=lambda r: r.avg_var, default=None)
        if best_classical:
            c3.metric("Best classical (passing)", f"{best_classical.avg_var:.2%}", best_classical.name)
        c4.metric("Verdict", {"win": "LSTM improves ✅", "tie": "Competitive ≈",
                              "framework": "Framework ✓"}[verdict])

        if verdict == "win":
            st.success("**Result: the refined LSTM improves on the classical benchmark** — "
                       "it passes both coverage tests at lower capital. " + " ".join(summary_lines))
        elif verdict == "tie":
            st.info("**Result: the refined LSTM is competitive** — it passes both coverage tests. "
                    + " ".join(summary_lines))
        else:
            st.warning("**Result on this dataset:** calibration measurably improves the LSTM, but the "
                       "classical baselines remain the benchmark. " + " ".join(summary_lines))

        st.markdown("### Backtest comparison")
        df = pd.DataFrame([{
            "Estimator": r.label,
            "Type": "Classical" if r.kind == "classical" else "LSTM",
            "Breaches": r.breaches,
            "Breach Rate": f"{r.breach_rate:.2%}",
            "Avg VaR (capital)": f"{r.avg_var:.2%}",
            "Kupiec p": f"{r.kupiec_p:.3f}",
            "Christoffersen p": f"{r.christ_p:.3f}",
            "Verdict": "✅ PASS" if r.passes else "❌ FAIL",
        } for r in rows])
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"Test window {meta['test_start']} → {meta['test_end']} · {meta['n_test']} days · "
                   f"calibration k={meta['k']} and ensemble weight w={meta['w']} fit on 2023 validation only.")

        st.markdown("### The refinement in action")
        fig = go.Figure()
        show = ["Historical VaR", "LSTM (baseline)", "LSTM (calibrated)", "LSTM+EWMA (ensemble)"]
        colors = {"Historical VaR": "#1C7293", "LSTM (baseline)": "#C2535B",
                  "LSTM (calibrated)": "#F4A259", "LSTM+EWMA (ensemble)": "#2A9D8F"}
        for name in show:
            s = series[name].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s, name=name, mode="lines",
                                     line=dict(color=colors.get(name), width=2)))
        fig.add_trace(go.Bar(x=r_test.index, y=(-r_test).clip(lower=0), name="Realized loss",
                             marker_color="#cccccc", opacity=0.5))
        fig.update_layout(height=460, xaxis_title="Date",
                          yaxis_title=f"{int(confidence*100)}% VaR (fraction of NAV)",
                          legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The baseline LSTM (red) sits far above realized losses. Calibration (orange) and "
                   "the ensemble (green) pull it toward the classical level (teal) — a measurable "
                   "improvement in capital efficiency, fit only on validation data.")

elif _view_idx == 1:
    st.header("Live VaR — Latest Estimates")
    portfolio_value = st.number_input("Portfolio Notional (₹)", value=10_000_000, step=1_000_000)

    latest = baselines.dropna().iloc[-1]
    latest_date = baselines.dropna().index[-1].date()
    st.caption(f"Latest data: {latest_date}")

    cols = st.columns(len(latest))
    for col, (name, var_pct) in zip(cols, latest.items()):
        col.metric(name.replace("_", " ").title(),
                   f"₹{var_pct * portfolio_value:,.0f}",
                   f"{var_pct:.2%} of NAV")

    st.markdown("### Recent VaR trajectory")
    recent = baselines.dropna().tail(252)
    fig = go.Figure()
    for c in recent.columns:
        fig.add_trace(go.Scatter(x=recent.index, y=recent[c], name=c, mode="lines"))
    fig.update_layout(height=420, xaxis_title="Date",
                      yaxis_title=f"{int(confidence*100)}% VaR (% of NAV)")
    st.plotly_chart(fig, use_container_width=True)


elif _view_idx == 2:
    st.header("Historical Backtest — Breach Analysis")
    st.caption("Classical methods plus the deep-learning variants, graded over the test window.")
    var_df, ret_series = cached_all_series(confidence)
    test = var_df.dropna(how="all").join(ret_series.rename("ret"), how="inner")
    test["loss"] = -test["ret"]

    rows = []
    for c in var_df.columns:
        sub = test[[c, "loss"]].dropna()
        if len(sub) == 0:
            continue
        breaches = int((sub["loss"] > sub[c]).sum())
        rate = breaches / len(sub)
        expected = 1 - confidence
        status = "🟢 OK" if abs(rate - expected) < 0.005 else (
            "🔴 UNDER" if rate > expected else "🟡 OVER")
        is_lstm = "LSTM" in c
        rows.append({"Estimator": c, "Type": "LSTM" if is_lstm else "Classical",
                     "Obs": len(sub), "Breaches": breaches,
                     "Breach Rate": f"{rate:.2%}", "Expected": f"{expected:.2%}", "Status": status})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("### VaR vs realized loss")
    chosen = st.selectbox("Estimator", list(var_df.columns))
    df = test[[chosen, "loss"]].dropna().tail(500)
    fig = go.Figure()
    line_color = "#2A9D8F" if "LSTM" in chosen else "#1F3864"
    fig.add_trace(go.Scatter(x=df.index, y=df[chosen], name="VaR", line=dict(color=line_color)))
    fig.add_trace(go.Bar(x=df.index, y=df["loss"], name="Realized loss", marker_color="#bbbbbb"))
    fig.update_layout(height=440, xaxis_title="Date", yaxis_title="% of NAV")
    st.plotly_chart(fig, use_container_width=True)


elif _view_idx == 3:
    st.header("Stress Event Replay")
    st.caption("How each method — classical and deep-learning — behaved during real crises.")
    cfg = load_config()
    var_df, ret_series = cached_all_series(confidence)
    names = [e["name"] for e in cfg["stress_events"]]
    chosen_name = st.selectbox("Event", names)
    event = next(e for e in cfg["stress_events"] if e["name"] == chosen_name)
    start = pd.Timestamp(event["start"]) - pd.Timedelta(days=30)
    end = pd.Timestamp(event["end"]) + pd.Timedelta(days=60)
    win = var_df.loc[start:end]
    rwin = ret_series.loc[start:end]

    if len(rwin) == 0:
        st.info("This stress event falls outside the current test window, so the deep-learning "
                "series are not available here. The classical view covers the full history.")
        base_only, ret_full = cached_baselines(confidence)
        win = base_only.dropna().loc[start:end]
        rwin = ret_full.loc[start:end]

    c1, c2, c3 = st.columns(3)
    if len(rwin) > 0:
        c1.metric("Worst single-day loss", f"{(-rwin.min()):.2%}", f"on {rwin.idxmin().date()}")
        c2.metric("Cumulative return", f"{((1 + rwin).prod() - 1):.2%}")
        c3.metric("Annualised vol", f"{(rwin.std() * 252**0.5):.2%}")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.5, 0.5], vertical_spacing=0.08,
                        subplot_titles=("VaR estimates (classical + deep learning)", "Daily returns"))
    palette = {"Historical VaR": "#1F3864", "Parametric-EWMA": "#7FB3D5",
               "Expected Shortfall": "#C2535B", "LSTM (baseline)": "#E67E22",
               "LSTM+EWMA (blended)": "#2A9D8F"}
    for c in win.columns:
        fig.add_trace(go.Scatter(x=win.index, y=win[c], name=c, mode="lines",
                                 line=dict(color=palette.get(c))), row=1, col=1)
    fig.add_trace(go.Bar(x=rwin.index, y=rwin,
                         marker_color=["red" if r < 0 else "green" for r in rwin],
                         showlegend=False), row=2, col=1)
    fig.add_vrect(x0=event["start"], x1=event["end"], fillcolor="orange", opacity=0.15,
                  line_width=0, annotation_text="Event window", row="all", col=1)
    fig.update_layout(height=700)
    st.plotly_chart(fig, use_container_width=True)


elif _view_idx == 4:
    st.header("Model Diagnostics")
    outputs = Path(__file__).resolve().parent.parent / "outputs"

    st.markdown("### Coverage Test Results (99% VaR)")
    p = outputs / "backtest_results_99.csv"
    if p.exists():
        st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True)
    else:
        st.info("Run `python -m src.backtest` to generate coverage tests.")

    st.markdown("### LSTM Training History")
    p = outputs / "training_history.csv"
    if p.exists():
        hist = pd.read_csv(p)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["epoch"], y=hist["train_loss"], name="Train", mode="lines+markers"))
        fig.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_loss"], name="Val", mode="lines+markers"))
        fig.update_layout(height=380, xaxis_title="Epoch", yaxis_title="MSE")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run `python -m src.train_lstm` to generate training history.")
