# Video Transcript — Project Demo (~2.5–3 minutes)

A clean, honest read-through. Speak calmly and at a natural pace. Timings are a
guide. Fill the two [bracketed] numbers from your real `python -m src.comparison`
run — the values below are from the current synthetic run and will differ on live data.

---

**[0:00 — Intro]**

"Hello, I'm Rakesh Kumar, BITS ID 2024AA05857. This is a demonstration of my M.Tech
dissertation: a real-time market risk dashboard that uses deep learning to forecast
Value-at-Risk for Indian equity portfolios, and rigorously benchmarks it against the
traditional methods."

**[0:18 — The problem]**

"Value-at-Risk, or VaR, estimates the worst expected one-day loss of a portfolio at a
given confidence level. It's the foundation of how financial institutions size margin
and capital. The traditional ways of computing it — Historical simulation, EWMA-based
parametric VaR, and Expected Shortfall — are well-established, but they share a
structural weakness: they rely on a rolling window of past returns, so they react
slowly to sudden market stress and stay elevated long after it passes. This is called
procyclicality, and it's a documented concern of both the Basel Committee and Indian
regulators. My project asks a clear question: can a deep learning model, using the
forward-looking India VIX, do better?"

**[0:48 — The system]**

"The entire pipeline runs with a single command. It fetches NIFTY 50 and India VIX
data, builds synthetic portfolios, computes the three classical baselines, trains a
compact LSTM — about fourteen thousand parameters — to forecast next-day volatility,
and backtests every method using the industry-standard Kupiec and Christoffersen
coverage tests. It's roughly eighteen hundred lines of Python, with eight unit tests,
all passing, and it's fully reproducible."

**[1:15 — The comparison view]**

"Here is the headline comparison. The three classical baselines are well-calibrated —
their breach rates are close to the target, and they pass both coverage tests. The
baseline LSTM, by contrast, is over-conservative: it predicts higher volatility than
the market realizes, so its VaR sits well above the classical methods and it never
breaches — which sounds safe, but it means locking up too much capital."

**[1:40 — The refinement]**

"To address this, I applied two refinements, both fit only on validation data, never
on the test set: a calibration factor, and an ensemble with EWMA volatility. These
reduced the LSTM's average capital requirement by [24]% — a clear, measurable
improvement. In this chart, the red line is the baseline LSTM, high above realized
losses; calibration in orange and the ensemble in green pull it down toward the
classical benchmark in teal."

**[2:05 — Honest finding]**

"Being fully transparent: on this evaluation window, the refined LSTM still does not
outperform the classical baselines on the coverage tests — the classical methods
remain the benchmark. And that is a legitimate, useful finding. The contribution of my
dissertation is not a claim that deep learning wins; it's a rigorous, reproducible
framework that fairly tests whether it does, and honestly reports the result — along
with a clear diagnosis of why the LSTM behaves this way and the specific next steps to
improve it."

**[2:30 — Close]**

"To summarize: a complete, tested, reproducible pipeline; classical baselines validated
on Indian market data; an LSTM with calibration and ensemble refinements; stress-event
analysis for COVID and the 2024 election; and an interactive dashboard — all running on
an ordinary laptop. Thank you for watching."

---

## If your real-data run gives a different verdict

- **If the refined LSTM PASSES both tests at lower capital (verdict: win):** replace the
  [2:05] paragraph with — "And here is the key result: after these refinements, the LSTM
  passes both coverage tests at a lower capital requirement than the best classical
  method. It matches the statistical validity of the traditional approach while locking
  up less capital — a genuine improvement on this data."

- **If it PASSES but not cheaper (verdict: tie):** — "After these refinements, the LSTM
  passes both coverage tests, making it competitive with the established classical
  methods — a meaningful result for a deep-learning approach on a dataset this size."

Use the branch that matches your actual `comparison` output. Never claim "win" unless
the tool prints `VERDICT: win`.

---

## Recording checklist

- [ ] Run `python -m src.run_all` on real NIFTY 50 data first
- [ ] Note your real [baseline VaR] and [calibration drop %] from `python -m src.comparison`
- [ ] `streamlit run src/dashboard.py`, land on the ⭐ LSTM vs Classical view
- [ ] Screen-record at 1080p (OBS / Win+G / Cmd+Shift+5)
- [ ] Keep browser at 100% zoom so the comparison view fits one screen
- [ ] Export MP4; if a size limit applies: `ffmpeg -i raw.mp4 -crf 30 demo.mp4`
