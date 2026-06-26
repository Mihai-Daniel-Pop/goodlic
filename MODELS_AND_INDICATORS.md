# 🧠 How It Actually Works — Models & Indicators

Plain-English cheat sheet for the viva/defense. Every formula here matches your real code in `src/preprocessor.py`.

---

# PART 1 — The Three Models

## 🌲 Random Forest

**The building block: a decision tree.** A tree asks yes/no questions about the features and splits the data:
> "Is RSI > 70? → yes → is momentum positive? → no → predict DOWN."

Each path down the tree ends in a prediction (UP or DOWN).

**The problem:** one tree memorizes the training data (overfits) and is unreliable.

**The fix — a "forest":**
- Build **hundreds** of trees (yours: 400).
- Each tree is trained on a **random subset of the rows** AND only sees a **random subset of the features** at each split. That randomness is why it's called *random* forest.
- Every tree votes UP or DOWN. **Majority wins.**

**Why it works:** individual trees are wrong in *different* ways; averaging their votes cancels out the noise. This is called **bagging** (bootstrap aggregating).

**Bonus:** it can tell you **feature importance** — how often and how usefully each feature was used to split. That's what your Feature Importance tab shows.

---

## 🚀 XGBoost (Gradient Boosting)

Also uses decision trees, but built **one after another** instead of all at once.

1. Tree 1 makes predictions. It gets a lot wrong — call those mistakes the **residuals**.
2. Tree 2 is trained specifically to predict **Tree 1's mistakes**.
3. Tree 3 predicts the mistakes that *remain*.
4. Repeat ~400 times. Each tree is shallow (depth 5) and only nudges the result a little (learning rate 0.05), so no single tree dominates.

Final prediction = **sum of all the trees' small corrections**.

**"Gradient"** = each new tree is fit to the *gradient of the loss function* (the direction that reduces error fastest) — a fancy way of saying "focus on what's still wrong."

**Why it's usually the best on tabular data:** boosting relentlessly attacks the remaining errors, and built-in regularization (`subsample`, `colsample`) stops it from overfitting.

**RF vs XGBoost in one line:** RF builds many trees *in parallel and averages*; XGBoost builds them *in sequence, each fixing the last*.

---

## 🔁 LSTM (Long Short-Term Memory)

The two tree models look at **one day's features in isolation**. The LSTM looks at a **sequence — the last 30 days, in order.** That's the whole point: it's aware of *time*.

It's a **Recurrent Neural Network**: it reads the days one at a time and carries a running **memory** (the "cell state") forward. At each day, three little gates decide what to do with that memory:

| Gate | Job |
|------|-----|
| **Forget gate** | how much of the old memory to throw away |
| **Input gate** | how much of today's new info to store |
| **Output gate** | what part of memory to emit right now |

Each gate is itself a tiny neural network outputting a number 0–1.

**Why bother:** it can learn patterns that *unfold over time* — e.g. "RSI has been climbing for 5 days while volume keeps falling" — which a tree, seeing only today's snapshot, can't.

**Your config:** 2 stacked LSTM layers, 96 hidden units, dropout 0.3, reads a 30-day window. Slower to train (it's a neural net), no easy feature importance.

**Ensemble:** runs all three, averages their probabilities. Each model has different blind spots; averaging covers them.

---

# PART 2 — The Indicators (with real formulas)

First, two words that appear everywhere:

- **SMA** = **Simple Moving Average** — the plain average of the last N closing prices. (Not "small.")
- **EMA** = **Exponential Moving Average** — same idea, but recent days count more than old ones. Reacts faster.

---

## Returns & Volatility (the basics)

| Feature | Formula | Meaning |
|---|---|---|
| `Return_1d` | `(close − yesterday) / yesterday` | today's % change |
| `Return_5d / 10d` | % change over 5 / 10 days | short-term momentum |
| `LogReturn_1d` | `ln(close / yesterday)` | same as return, nicer math |
| `Volatility_5/10/20d` | **standard deviation** of daily returns over that window | how wildly it's been swinging |
| `Momentum_10d` | `close / close_10_days_ago − 1` | net move over 10 days |

---

## RSI — Relative Strength Index

**What it measures:** the ratio of up-moves to down-moves over 14 days. Scaled 0–100.

**How it's calculated (your code):**
```
gain = average of the UP moves over 14 days
loss = average of the DOWN moves over 14 days
RS   = gain / loss
RSI  = 100 − 100 / (1 + RS)
```
- All up days → RS huge → RSI near **100**.
- All down days → RS near 0 → RSI near **0**.
- **>70 = overbought** (ran up fast, may pull back). **<30 = oversold** (may bounce).

---

## MACD — Moving Average Convergence Divergence

**What it measures:** momentum, by comparing a **fast** average to a **slow** one.

**How it's calculated (your code):**
```
MACD        = EMA(12) − EMA(26)      ← fast minus slow
MACD_Signal = EMA(9) of the MACD line ← a smoothed version
MACD_Hist   = MACD − MACD_Signal      ← the gap between them
```
- MACD **positive** → the 12-day trend is above the 26-day → upward momentum.
- When MACD crosses **above** its signal line → classic bullish signal (and vice-versa).
- The histogram is "momentum of the momentum" — it grows as a move accelerates.

"Convergence/divergence" just means the two averages drifting together or apart.

---

## Bollinger Bands (BB)

**What it is:** a channel drawn 2 standard deviations above and below the 20-day average. Price almost always stays inside it.

**How it's calculated (your code):**
```
middle = SMA(20)
upper  = middle + 2 × std(20)
lower  = middle − 2 × std(20)

BB_Position = (close − lower) / (upper − lower)   → 0 at lower band, 1 at upper
BB_Width    = (upper − lower) / middle            → how wide the channel is
```
- **BB_Position** tells you *where in the channel* price sits (near the top = stretched high).
- **BB_Width** tells you *volatility*: a narrow band ("squeeze") often comes right before a big move.

---

## ATR — Average True Range

**What it measures:** the average size of a daily price swing = pure volatility.

**How it's calculated (your code):**
```
true range = max( high−low,  |high − prev_close|,  |low − prev_close| )
ATR        = 14-day average of true range
ATR_14_Norm = ATR / close     ← divided by price so it's comparable across stocks
```
High ATR = the stock moves a lot each day.

---

## OBV — On-Balance Volume

**What it measures:** whether volume confirms the price trend.

**How it's calculated (your code):**
```
each day: +volume if it closed UP,  −volume if it closed DOWN
OBV = running cumulative total of that
OBV_Norm = z-score of OBV over 20 days (so it's not a giant number)
```
Rising OBV = buying pressure backing the move up. Price up but OBV flat = weak, suspicious rally.

---

## Volume & Moving-Average ratios

| Feature | Formula | Meaning |
|---|---|---|
| `Volume_Ratio` | `volume / 20-day avg volume` | >1 = unusually busy day |
| `Close_SMA10_Ratio` | `close / SMA(10)` | price vs its short trend |
| `Close_SMA50_Ratio` | `close / SMA(50)` | price vs its long trend |
| `SMA10_SMA50_Ratio` | `SMA(10) / SMA(50)` | **golden cross** (>1, bullish) / **death cross** (<1, bearish) |

---

## Stochastic Oscillator (Stoch K / D)

**What it measures:** where today's close sits inside the recent high–low range. 0–100.

**How it's calculated (your code):**
```
Stoch_K = 100 × (close − 14-day low) / (14-day high − 14-day low)
Stoch_D = 3-day average of Stoch_K (a smoother version)
```
- K near **100** = closing at the top of its recent range (strong).
- K near **0** = closing at the bottom (weak).

---

# PART 3 — Market Context (SPY + VIX)

- **SPY** = the SPDR S&P 500 ETF — used as a stand-in for "the whole US market." ✅ you had this right.
- **VIX** = the volatility index, the market's **"fear gauge"** — high VIX = investors are scared/expecting big swings. ✅ you had this right too.

| Feature | Formula | Meaning |
|---|---|---|
| `SPY_Return_1d / 5d` | SPY's % change | what the whole market did |
| `VIX_Level` | the VIX value | current fear level |
| `VIX_Change_1d` | VIX's daily % change | is fear rising? |
| `VIX_MA20_Ratio` | `VIX / 20-day avg VIX` | fear vs its recent norm |
| `Excess_Return_1d` | `stock return − SPY return` | did the stock beat the market today? |
| `RelStrength_20d` | 20-day stock return ÷ SPY's | is it outperforming lately? |
| `Beta_60d` | `cov(stock, SPY) / var(SPY)` over 60 days | how hard it moves per 1% market move (β=2 → twice as hard) |

**Why include them:** individual stocks rarely move against the whole market. Telling the model "the market dropped 2% and fear is spiking" is real context that helps it generalize.

---

## 🎤 If they ask "explain X" — 10-second answers

- **Random Forest:** "Hundreds of decision trees on random data slices; they vote."
- **XGBoost:** "Trees built one after another, each fixing the last one's mistakes."
- **LSTM:** "A neural net that reads the last 30 days in order and keeps a memory."
- **RSI:** "Up-moves vs down-moves over 14 days, scaled 0–100. Over 70 overbought."
- **MACD:** "Fast 12-day average minus slow 26-day average — measures momentum."
- **Bollinger Bands:** "A channel 2 std-devs around the 20-day average; tells you if price is stretched and how volatile it is."
- **ATR:** "Average daily price range — pure volatility."
- **OBV:** "Running volume tally, +on up days −on down days; confirms trends."
- **SMA:** "Simple moving average — the average close over N days."
- **Beta:** "How much the stock moves relative to the market."
