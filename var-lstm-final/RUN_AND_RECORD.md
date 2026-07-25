# Path B — Run on Real Data, Then Record

This guide takes you from the code to a finished demo video, using **live NIFTY 50
data** so your results are real and defensible.

---

## Step 1 — Set up (10 min, one time)

```bash
unzip var-lstm.zip
cd var-lstm
python -m venv venv
source venv/bin/activate           # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Step 2 — Run on REAL data (5-10 min)

```bash
rm -rf data/                       # clear any cached synthetic data
python -m src.run_all              # fetches real NIFTY 50 + India VIX, trains LSTM, backtests
python -m src.comparison           # prints the honest LSTM-vs-classical verdict
```

The `comparison` command prints one of three verdicts:

- **VERDICT: win**  → a refined LSTM PASSES both tests AND uses less capital than the
  best classical method. This is the "LSTM improves VaR" result. Record the WIN branch.
- **VERDICT: tie**  → a refined LSTM PASSES both tests. Competitive. Record the TIE branch.
- **VERDICT: framework** → LSTM still over-conservative. Record the FRAMEWORK branch.

**Copy the printed table and verdict — you'll need the exact numbers for narration.**

## Step 3 — Launch the dashboard

```bash
streamlit run src/dashboard.py
```

Your browser opens at `http://localhost:8501`. The default view is
**⭐ LSTM vs Classical** — the one built for filming. It shows:
- metric strip (baseline VaR → calibrated VaR → capital saved → verdict)
- a colour-coded verdict banner (green = win, blue = tie, amber = framework)
- the full backtest table with PASS/FAIL per estimator
- the refinement chart (baseline pulled down toward classical)

## Step 4 — Record (5 min)

Use any screen recorder (Windows Game Bar `Win+G`, macOS `Cmd+Shift+5`, or OBS).
Record at 1080p. Follow the script in `RECORDING_SCRIPT.md`, picking the branch
that matches your Step 2 verdict.

**Recommended shot list (2-3 min total):**
1. Title / intro (spoken over the ⭐ view)              ~20s
2. The problem: procyclicality of classical VaR         ~25s
3. Terminal: `python -m src.run_all` (or pre-run)       ~20s
4. ⭐ view: metric strip + verdict banner               ~30s
5. ⭐ view: backtest table, walk through PASS/FAIL       ~30s
6. ⭐ view: the refinement chart                         ~25s
7. Stress-event view (view 3)                           ~20s
8. Close / summary                                      ~15s

## Step 5 — Upload

Export as MP4, keep under any size limit your portal specifies. If BITS needs
< 10 MB, use: `ffmpeg -i raw.mp4 -vcodec libx264 -crf 30 -preset slow demo.mp4`

---

## Important honesty note

Whatever verdict you get, the script has a branch that presents it **truthfully and
confidently**. Do not claim "win" if your verdict is "framework" — examiners will
open your CSV. The framework/negative-result branch still earns full marks because
your supervisor endorsed it in writing and the contribution is the rigorous
evaluation, not a guaranteed model victory.
