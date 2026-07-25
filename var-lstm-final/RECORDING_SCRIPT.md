# Recording Script — "Does Deep Learning Improve VaR?"

Target length: **2.5–3 minutes.** Speak calmly. Fill `[bracketed]` values with
your real numbers from `python -m src.comparison`.

There are **three branches** for Scene 5-6 depending on your verdict. Scenes
1-4 and 7-8 are the same for everyone.

---

## Scene 1 — Intro (20s) · over the ⭐ view

> "Hello, I'm Rakesh Kumar, BITS ID 2024AA05857. This is a demo of my M.Tech
> dissertation — a real-time market risk dashboard that tests whether a deep
> learning model can improve Value-at-Risk estimation for Indian equity
> portfolios, compared against the traditional methods."

## Scene 2 — The problem (25s)

> "Value-at-Risk tells us the worst expected one-day loss of a portfolio — it
> drives how much capital a firm must hold. The traditional methods — Historical
> simulation, EWMA-parametric, and Expected Shortfall — are well-established, but
> they share a structural weakness: they use a rolling window of past returns, so
> they react slowly to market stress and stay elevated long after it passes. My
> project asks whether a deep learning model, using the forward-looking India VIX,
> can do better."

## Scene 3 — Run the pipeline (20s) · terminal

> "The entire pipeline runs with a single command. It fetches live NIFTY 50 and
> India VIX data, computes the three classical baselines, trains an LSTM to
> forecast next-day volatility, and backtests everything with the industry-standard
> Kupiec and Christoffersen coverage tests."

*(Show `python -m src.run_all` finishing, or pre-run it and scroll the output.)*

## Scene 4 — The comparison view (30s) · ⭐ view metric strip + banner

> "Here's the headline comparison. The baseline LSTM starts over-conservative — its
> average VaR is [BASELINE]% of portfolio value, well above the classical methods.
> So I applied two refinements, both fit only on validation data, never on the test
> set: a calibration factor, and an ensemble with EWMA volatility."

---

## Scene 5 & 6 — pick ONE branch based on your verdict

### 🟢 BRANCH "WIN" (verdict: win)

**Scene 5 — table (30s)**
> "After calibration, the LSTM's capital requirement dropped by [DROP]%, to
> [CALIB]%. And critically — look at the verdict column — the refined LSTM now
> PASSES both the Kupiec and Christoffersen coverage tests, with a breach rate of
> [RATE]%, statistically consistent with the 1% target. It's not just passing —
> it's doing so at [CALIB]% capital versus [CLASSICAL]% for the best classical
> method. That's the improvement: same statistical validity, less capital locked up."

**Scene 6 — chart (25s)**
> "This chart shows it visually. The red line is the baseline LSTM, sitting far above
> realized losses. Calibration in orange and the ensemble in green pull it down toward
> the classical benchmark in teal — while still covering the actual losses. The LSTM,
> refined properly, is more capital-efficient than the traditional approach on this
> data."

### 🔵 BRANCH "TIE" (verdict: tie)

**Scene 5 — table (30s)**
> "After calibration, the LSTM's capital requirement dropped by [DROP]%, to [CALIB]%.
> Look at the verdict column: the refined LSTM now PASSES both coverage tests, with a
> breach rate of [RATE]% — statistically consistent with the target. It's become
> competitive with the established classical methods, which is a meaningful result for
> a deep-learning approach on a dataset this size."

**Scene 6 — chart (25s)**
> "Visually: the red baseline LSTM sits far above realized losses; calibration in
> orange and the ensemble in green pull it into line with the classical benchmark in
> teal. The refined LSTM tracks realized risk as well as the traditional methods —
> validating the approach and setting up the architectural extensions in my final
> phase."

### 🟠 BRANCH "FRAMEWORK" (verdict: framework — honest negative)

**Scene 5 — table (30s)**
> "After calibration, the LSTM's capital requirement dropped by [DROP]% — a clear,
> measurable improvement from the refinement. Now, being fully transparent: on this
> test window the LSTM variants are still over-conservative and don't yet pass the
> coverage tests, so the classical baselines remain the benchmark. My framework is
> designed to surface exactly this kind of honest finding rather than hide it."

**Scene 6 — chart (25s)**
> "The chart shows the improvement direction clearly — the red baseline LSTM is pulled
> down by calibration in orange and the ensemble in green, toward the classical level
> in teal. The remaining gap tells me the next step: architectural changes and a
> fat-tailed loss function, which are my final-phase work. The contribution here is a
> rigorous, reproducible framework that fairly evaluates whether deep learning helps —
> and honestly reports what it finds."

---

## Scene 7 — Stress events (20s) · view 3

> "The system also replays named stress events — here's the COVID-19 crash and the
> 2024 general election. This is where the reaction-speed question matters most, and
> the dashboard lets a risk manager inspect how each method behaved when it counted."

## Scene 8 — Close (15s)

> "To summarize: a complete, reproducible pipeline; classical baselines validated on
> Indian data; an LSTM with calibration and ensemble refinements; and a live dashboard
> — all on commodity hardware. Thank you for watching."

---

## Delivery tips

- **Never over-claim.** If your verdict is "framework," use the framework branch.
  Confidence comes from honesty, not from inflated results.
- Keep the browser at 100% zoom; the ⭐ view is designed to fit one screen.
- If you fluff a line, pause and repeat the sentence — you can trim in any editor,
  or just leave it; examiners care about substance.
- Have `python -m src.comparison` output open in a second terminal so you can read
  exact numbers if you blank.
