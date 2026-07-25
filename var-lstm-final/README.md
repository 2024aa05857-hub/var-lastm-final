# Real-Time Market Risk Dashboard with VaR Prediction Using Deep Learning

![tests](https://github.com/rakesh2329/var-lstm/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**M.Tech Dissertation · BITS Pilani WILP · AI & ML**
Rakesh Kumar (2024AA05857) · Supervisor: Anil Kumar Singh (CTO & Founder, Lifesight)

---

## What this project does

Forecasts one-day **Value-at-Risk (VaR)** and **Expected Shortfall** for Indian
equity portfolios using an **LSTM** neural network, and benchmarks it rigorously
against three classical estimators:

| Method | Type |
|---|---|
| Historical Simulation VaR | Classical |
| Parametric VaR with EWMA volatility | Classical |
| Expected Shortfall (CVaR) | Classical |
| **LSTM volatility forecast -> VaR/ES** | **Deep learning** |

Evaluation uses **walk-forward backtesting** with the **Kupiec** and
**Christoffersen** coverage tests, plus stress-event case studies (COVID-19 2020,
Indian general election 2024). Delivered through an interactive **Streamlit dashboard**.

## Research question

Classical VaR methods use rolling windows of past returns, so they react slowly to
volatility regime shifts -- a well-documented weakness called *procyclicality*. This
project asks: **can an LSTM, using the forward-looking India VIX, produce
better-calibrated or more capital-efficient VaR than the classical methods?**

## Honest headline finding

On the evaluation window, the three classical baselines are **well-calibrated**
(they pass both coverage tests). The baseline LSTM is **over-conservative**.
Two refinements -- **validation-set calibration** and an **LSTM+EWMA ensemble** --
measurably reduce the LSTM's capital requirement (~24% lower average VaR). Whether
the refined LSTM ultimately matches or beats the classical baselines is
**data-dependent**; run the pipeline to see the current verdict:

```bash
python -m src.comparison     # prints verdict: win / tie / framework
```

This is an applied-engineering contribution: a **reproducible framework that fairly
tests whether deep learning improves VaR, and honestly reports what it finds.**

---

## Quick start

### Option A -- Local
```bash
git clone https://github.com/rakesh2329/var-lstm.git
cd var-lstm
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m src.run_all          # data -> baselines -> train LSTM -> backtest -> figures
python -m src.comparison       # LSTM-vs-classical verdict with refinements
streamlit run src/dashboard.py # interactive dashboard (opens in browser)
```

### Option B -- Google Colab
Open `notebooks/quickstart.ipynb` in Colab and **Run all**. No local setup needed.

### Run the tests
```bash
python -m pytest tests/ -v     # 8 unit tests
```

---

## The dashboard (5 views)

| View | Shows |
|---|---|
| LSTM vs Classical | Headline comparison: baseline -> calibrated -> ensemble vs classical, with verdict |
| Live VaR | Latest VaR from each estimator in Rs against portfolio notional |
| Historical Backtest | Breach analysis with pass/fail status per estimator |
| Stress Event Replay | COVID-19 and 2024 election windows, VaR vs realized returns |
| Diagnostics | Coverage-test results and LSTM training history |

---

## Project structure

```
var-lstm/
├── README.md
├── LICENSE
├── requirements.txt
├── .github/workflows/tests.yml   # CI: runs unit tests on push
├── configs/default.yaml          # all hyperparameters in one place
├── src/
│   ├── data_pipeline.py          # NIFTY 50 + India VIX fetch, cache, synthetic fallback
│   ├── portfolios.py             # synthetic portfolio generator
│   ├── classical_var.py          # Historical, EWMA-Parametric, Expected Shortfall
│   ├── lstm_model.py             # LSTM architecture + features + conversions
│   ├── train_lstm.py             # training loop with early stopping
│   ├── backtest.py               # walk-forward + Kupiec + Christoffersen
│   ├── comparison.py             # LSTM-vs-classical + calibration + ensemble
│   ├── stress_events.py          # COVID + 2024 election analysis
│   ├── dashboard.py              # Streamlit app (5 views)
│   └── run_all.py                # end-to-end pipeline runner
├── tests/test_all.py             # 8 unit tests
└── notebooks/quickstart.ipynb    # Colab-friendly walkthrough
```

## Methodology in brief

- **Data:** NIFTY 50 (`^NSEI`) + India VIX (`^INDIAVIX`) via `yfinance`, 2018-2025.
  A synthetic-data fallback keeps the pipeline runnable offline.
- **LSTM:** 2 layers, hidden size 32, ~14k parameters. Input: 60-day sequence of 6
  features (returns, abs returns, 5d & 22d realized vol, India VIX, VIX change).
  Output: next-day volatility (Softplus, always positive).
- **Conversion:** VaR = z * sigma-hat (Normal, or Student-t in refinements). ES via
  closed-form Normal formula.
- **Walk-forward:** train <= 2022, validate 2023, test 2024+. No look-ahead bias --
  scaling and calibration fit on training/validation only.

## Compliance note

Conducted under a No-Objection Certificate from Morgan Stanley HR for academic work
outside the firm. Uses **only public data**; no proprietary data, methods, or IP.

## License

MIT -- see [LICENSE](LICENSE).
