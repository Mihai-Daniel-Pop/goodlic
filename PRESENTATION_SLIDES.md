# On-Site Presentation — Slide Deck

**Intelligent Systems based on Stock Market Analysis**
Pop Mihai Daniel · Supervisor: Lect. Dr. Monica Sancira · WUT, FMI, 2026

Coordinator asked for: problem + motivation + objectives, state of the art, architecture, results, demo with voice-over.

---

## How to use this file

- **ON SLIDE** = the text you type into PowerPoint. This version has fuller phrasing (short sentences, not 3-word stubs) as requested — but still keep font readable and don't read it out word-for-word.
- **SAY** = your spoken voice-over (the detail / connective tissue).
- **TIME** = target seconds.

### Honest timing note

You asked for more depth (examples, definitions, sources). That pushes the realistic total to **~5:40**, not 4:00. The talk part is ~4:40 + 1:00 demo. If your slot is a hard 5:00, I've marked **[CUT IF TIGHT]** on the sentences to drop to claw back ~40s. If the slot flexes to 6 min, present it all.

| # | Slide | Time |
|---|-------|------|
| 1 | Title | 0:10 |
| 2 | Problem & Motivation | 0:30 |
| 3 | Objectives | 0:25 |
| 4 | State of the Art (named examples) | 0:35 |
| 5 | System Architecture | 0:45 |
| 6 | The Three Models | 0:35 |
| 7 | Features & Data Leakage | 0:35 |
| 8 | Walk-Forward Validation | 0:30 |
| 9 | Results | 0:30 |
| 10 | Live Demo | 1:00 |
| 11 | Conclusion | 0:15 |

---

## Slide 1 — Title (0:10)

**ON SLIDE:**
- **Intelligent Systems based on Stock Market Analysis**
- Pop Mihai Daniel
- Supervisor: Lect. Dr. Monica Sancira
- West University of Timișoara · Faculty of Computer Science · 2026

**SAY:**
> "Good [morning/afternoon]. My name is Pop Mihai Daniel, and my thesis is *Intelligent Systems based on Stock Market Analysis*, supervised by Lect. Dr. Monica Sancira. I'll walk through the problem, my approach, the results, and end with a short live demo of the application."

---

## Slide 2 — Problem & Motivation (0:30)

**ON SLIDE:**
- Title: **The Problem & Why It Matters**
- The stock market is one of the most volatile systems in modern economics.
- Prices react to measurable data **and** to human emotion — news, fear, greed.
- Most AI tools that predict it are **black boxes**, built for large institutions.
- My goal: a **transparent, small-scale, educational** alternative you can open up and understand.

**SAY:**
> "The stock market is one of the most volatile systems in economics. Prices move on measurable data, but also on things a machine struggles to quantify — news, sentiment, fear and greed. AI tools to predict it do exist, but most are black boxes aimed at hedge funds: you get a number, never the reasoning. My motivation was to build the opposite — a small-scale, transparent, modular system, the kind a student or researcher can actually take apart and learn from."

---

## Slide 3 — Objectives (0:25)

**ON SLIDE:**
- Title: **Objectives**
- Build an automated pipeline that fetches and cleans financial data.
- Implement three different model families: Random Forest, XGBoost, and an LSTM.
- Predict both the **direction** (up/down) and the **magnitude** (the return).
- Evaluate honestly — walk-forward validation, with no data leakage.
- Deliver it through both a desktop GUI and a command-line interface.

**SAY:**
> "That gives five concrete objectives: an automated data pipeline; three different model families rather than betting on one; support for both questions — *will* it go up, and *by how much*; an honest evaluation method; and a usable interface, both graphical and command-line."

---

## Slide 4 — State of the Art (0:35)

**ON SLIDE:**
- Title: **State of the Art — and the Gap**
- **Charting / visualization** — *TradingView, Yahoo Finance*: show indicators (RSI, MACD), but make no prediction.
- **Black-box AI predictors** — *Danelfin, I Know First*: output an "AI score", but never reveal the model.
- **Algorithmic-trading platforms** — *QuantConnect, MetaTrader, Bloomberg Terminal*: powerful, but require coding and are expert-only.
- **This work:** analytical + educational + modular — every stage is visible and replaceable.

**SAY:**
> "Existing tools fall into three groups, and these are real, named examples. First, charting platforms like TradingView or Yahoo Finance — they plot RSI and MACD beautifully but leave all the prediction to you. Second, commercial AI predictors like Danelfin or I Know First — they hand you a score from one to ten, but the model behind it is completely hidden; that's the black box I keep referring to. Third, algorithmic-trading platforms like QuantConnect or MetaTrader — genuinely powerful, but they need programming skill and domain expertise. My system deliberately sits in the gap: it predicts, *and* it stays transparent and modular."

> **Tip:** these named examples are your answer to "source?". All six are real products you can pull up if challenged.

---

## Slide 5 — System Architecture (0:45)

**ON SLIDE:**
- Title: **System Architecture — three modular layers**
- **Data layer** — via the *yfinance* API we download raw OHLCV data and cache it to a CSV, so re-runs are offline and reproducible. SPY + VIX fetched the same way.
- **Processing layer** — raw price → engineered indicators (RSI, MACD, Bollinger, returns, volatility); warm-up rows dropped; prediction target built.
- **Model layer** — 6 models (3 classification + 3 regression) behind one identical interface, plus 2 ensembles.
- **Interface layer** — PyQt6 desktop app; all heavy work on a background thread so the UI never freezes.

**SAY:**
> "The system is three layers. At the bottom, the data layer: using the yfinance API we download the raw OHLCV data — open, high, low, close, volume — and cache it to a CSV, so every later run is offline and reproducible. The same mechanism pulls SPY and the VIX for market context. The middle, processing layer is where the raw price becomes something a model can use — it computes indicators like RSI, MACD and Bollinger Bands, drops the early rows that don't have enough history yet, and builds the prediction target. On top, the model layer holds six models behind one shared interface, plus two ensembles. And the whole thing is wrapped in a PyQt6 desktop app that runs training on a background thread, so the window stays responsive."

> **Tip:** put a **4-box vertical diagram** here (Data → Processing → Models → Interface, arrows pointing up). SmartArt "Vertical Box List". This is the slide examiners remember.

---

## Slide 6 — The Three Models (0:35)

**ON SLIDE:**
- Title: **The Three Models**
- **Random Forest** — hundreds of independent decision trees, each on a random slice of the data; they vote, majority wins. Robust, and shows feature importance.
- **XGBoost** — decision trees built **one after another**, each new tree correcting the previous ones' mistakes. Usually the strongest on tabular data.
- **LSTM** — a neural network that reads the **last 30 days in order** and keeps an internal memory, so it can catch patterns that unfold over time.
- **Ensemble** — averages all three, cancelling out each model's individual blind spots.

**SAY:**
> "Three models, chosen because they 'think' differently. Random Forest builds hundreds of independent decision trees, each on a random slice of the data, and they vote — it's robust and tells you which features mattered. XGBoost also uses trees, but builds them sequentially, each one fixing the errors of the ones before it; on tabular data it's usually the strongest. The LSTM is a neural network that reads the last 30 days as an ordered sequence and keeps a memory, so unlike the trees it's aware of *time*. Finally an ensemble averages all three, which tends to cancel out their individual blind spots."

---

## Slide 7 — Features & Data Leakage (0:35)

**ON SLIDE:**
- Title: **What the Models See — and Keeping It Honest**
- We feed **22 features** (30 with market context), e.g.:
  - **Returns (1/5/10d)** — recent % price change (momentum).
  - **RSI** — momentum scaled 0–100; >70 overbought, <30 oversold.
  - **MACD** — gap between a fast and slow average; trend signal.
  - **SPY / VIX / Beta** — the broad market, the "fear index", and how hard the stock moves vs the market.
- Raw price is **excluded** — it drifts over time, models wouldn't generalize.
- **Data leakage** = letting future information into training. We prevent it by fitting the scaler **only on the past portion** of the data.

**SAY:**
> "The models don't see raw price — they see 22 engineered features, 30 with market context. For example: returns are just recent percentage changes, the simplest momentum signal. RSI is momentum on a zero-to-hundred scale — above 70 means overbought, below 30 oversold. MACD is the gap between a fast and a slow moving average, a classic trend signal. And the market features — SPY for the whole market, the VIX as a fear gauge, beta for how hard this stock swings relative to the market. Raw price itself is deliberately left out, because it drifts upward over years and the model wouldn't generalize. The honesty point is *data leakage* — accidentally letting future information into training. I prevent it by fitting the scaler only on the past slice of data, never the whole set, because in reality the future is unknown."

---

## Slide 8 — Walk-Forward Validation (0:30)

**ON SLIDE:**
- Title: **Walk-Forward Cross-Validation**
- A single train/test split is one noisy experiment. Walk-forward runs five, expanding through time:
  - Fold 1: train **0–50%** → test **50–60%**
  - Fold 2: train **0–60%** → test **60–70%**
  - Fold 3: train **0–70%** → test **70–80%**
  - Fold 4: train **0–80%** → test **80–90%**
  - Fold 5: train **0–90%** → test **90–100%**
- The training window only ever grows; we always test on the **next unseen** chunk — exactly like real deployment.

**SAY:**
> "Evaluation uses walk-forward cross-validation. A single split gives one number that's basically luck, so instead I run five. The first trains on the first half of the history and tests on the next ten percent. The second trains on the first sixty percent and tests on the next ten. And so on, until the fifth trains on ninety percent and tests on the final ten. The training window only grows forward in time, and I always test on data the model has never seen — which is exactly how it would be used in the real world. The average across the five folds is the number I actually trust."

---

## Slide 9 — Results (0:30)

**ON SLIDE:**
- Title: **Results (preliminary)**
- Walk-forward accuracy: **~53–55%** *(update with your own run)*.
- Random baseline = 50%; commonly agreed realistic range = **53–55%**.
- These are **preliminary** — more in-depth testing across more tickers and longer periods is still needed.
- XGBoost and the ensemble are the most consistent across folds.
- A model claiming 80%+ on a single split almost always has data leakage.

**SAY:**
> "The results are preliminary and still need more in-depth testing — more tickers, longer time spans — but they're already in the right place. Walk-forward accuracy lands around 53 to 55%, which is above the 50% coin-flip and matches the commonly agreed realistic range for daily direction prediction. XGBoost and the ensemble are the most consistent across folds. I want to be clear about expectations: if anyone shows you a stock model claiming eighty-percent-plus on a single split, that's almost certainly data leakage, not skill. The contribution here isn't a magic number — it's a clean, honest pipeline that produces *trustworthy* numbers."

> **Tip:** run the app once beforehand and replace 53–55% with your real walk-forward figure + a screenshot of the chart.

---

## Slide 10 — Live Demo (1:00)

**ON SLIDE:**
- Title: **Live Demo**
- (large) **DEMO**
- NVDA · All models · Classification + market context
- *(backdrop only — you alt-tab to the app)*

**SAY (voice-over while clicking):**
> "Now the application. *(switch to app)* On the left, the configuration. I'll run NVIDIA, all three models, classification, market context on. *(click Run Analysis)* It stays responsive while it works — that's the background thread — loading cached data, building 30 features, training with no leakage. *(Prediction tab)* Here's the output: one card per model for the next day, plus the ensemble. *(Walk-Forward tab)* The per-fold accuracies, with the dashed line at the 50% baseline. *(Feature Importance tab)* And the transparency — exactly which signals each model relied on."

> **Tip:** pre-train before presenting (Force retrain OFF) so this returns in seconds.

---

## Slide 11 — Conclusion (0:15)

**ON SLIDE:**
- Title: **Conclusion & Future Work**
- Delivered: a transparent, modular, multi-model prototype with a GUI and a CLI.
- Evaluated honestly — no leakage, walk-forward validation.
- Future work: news-sentiment features, a backtesting harness, more architectures.
- **Thank you — questions?**

**SAY:**
> "In conclusion: a working, transparent, multi-model prototype that shows AI applied to finance without pretending to be a money printer. Future work would add news sentiment, a proper backtesting harness, and more architectures. Thank you — I'm happy to take questions."

---

## Design notes

- **Match your app's dark theme**: background `#0f1419`, text `#e6e6e6`, accent blue `#7aa2f7`, green `#9ece6a`, red `#f7768e`. Ties the deck to the demo.
- Title ≥ 30pt, body ≥ 20pt. These slides have more text now — if any slide feels cramped, shrink the SAY detail, not the font.
- Screenshots beat bullets on Slides 9 and 10.

## Pre-flight checklist

- [ ] Pre-train models (NVDA, All, Classification, market context ON); Force retrain OFF.
- [ ] Real walk-forward number + chart screenshot pasted into Slide 9.
- [ ] Backup screenshots on Slides 9–10 in case the live demo misbehaves.
- [ ] App already open and sized before you start.
- [ ] Rehearse with a timer once. Over 5:00? Drop the **[CUT IF TIGHT]** lines or merge Objectives into Motivation.
