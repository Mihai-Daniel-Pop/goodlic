# 🍼 Dead-Simple Cheat Sheet

No math. No code. Just "what is this thing, in human words."

---

# The 3 Models

### 🌲 Random Forest
Imagine asking **400 people** "will the stock go up or down tomorrow?" — each person saw a different slice of the history and follows their own little flowchart of yes/no questions. Everyone votes, you go with the **majority**. That's it.

### 🚀 XGBoost
Imagine **one student** does the homework and gets a bunch wrong. The next student studies **only the mistakes** and fixes them. The next one fixes whatever's still wrong. Do this 400 times and almost all the mistakes get patched. The final answer is everyone's corrections stacked together.
> RF = lots of people voting at once. XGBoost = a chain of people each fixing the last guy's errors.

### 🔁 LSTM
The two tree models only look at **today**. The LSTM reads the **last 30 days like a story**, in order, and remembers it. So it can notice stuff like "this has been quietly creeping up all month."

### 🤝 Ensemble
Ask all three, **average their answers**. They're each blind in different spots, so the average is safer than trusting one.

---

# The Indicators (price stuff)

### Returns
How much the price changed, as a **percentage**. Up 2%, down 1%, etc. The most basic signal.

### Volatility
How **jumpy/nervous** the price has been lately. Calm and steady = low. Bouncing all over = high.

### RSI — the "hype meter" (0 to 100)
- Near **100** = people have been **buying like crazy** → "overbought," might cool off.
- Near **0** = people have been **dumping it** → "oversold," might bounce back.
- Over 70 = hot. Under 30 = beaten down.

### MACD — "is it speeding up?"
Compares a **fast average** (recent days) to a **slow average** (more days). If the fast one is **above** the slow one, the stock's been **gaining speed upward**. Positive = momentum up, negative = momentum down.

### Bollinger Bands — the "lane"
Draw a **normal lane** around the price.
- Price near the **top of the lane** = stretched high. Near the **bottom** = stretched low.
- When the lane gets **really narrow**, the stock's been super calm — and calm usually **explodes into a big move** soon.

### Standard deviation (the word inside Bollinger)
Just means **"how spread out the numbers are."** All bunched together = small. All over the place = big. It's the nerdy word for "how jumpy."

### ATR — "how much it bounces in a day"
On a normal day, how far does the price **swing around**, on average? Big number = wild stock. Small = calm stock.
> We divide it by the price so a swing on a $10 stock and a swing on a $1000 stock can be **compared fairly**.

### OBV — "is there real buying behind it?"
A running tally: **add** the day's trading volume when the price goes up, **subtract** it when it goes down. If the tally keeps **rising**, there's genuine buying pressure pushing the price up (not just a fluke).

### Volume Ratio
Was **today busier than usual?** Above 1 = more trading than a normal day (something's up).

### SMA (Simple Moving Average)
The **average price over the last X days** (10, 20, 50…). It smooths out the daily jiggle so you can see the actual **trend**.

### SMA ratios / "golden cross"
Compare the **short-term average** to the **long-term average**:
- Short above long = **uptrend** (the famous "golden cross").
- Short below long = **downtrend** ("death cross").

### Momentum
How far the price has moved over the **last 10 days** — the net push.

### Stochastic
Where today's close landed **inside its recent high-to-low range**. Closed near the **top** = strong day. Near the **bottom** = weak day.

---

# Market Context (SPY + VIX)

### SPY
A stand-in for **"the whole US stock market."** If SPY's up, the market's up.

### VIX — the "fear meter"
How **scared** the market is. High VIX = people panicking / expecting big swings. Low VIX = calm.

### Beta — "how hard it copies the market"
How much your stock **amplifies** the market's moves.
- Beta **1** = moves with the market.
- Beta **2** = market up 1%, your stock jumps ~2% (and drops 2% when the market drops) = wild child.
- Beta **0.5** = chill, moves half as much.

### Excess return
Did your stock **beat the market** today? (Your stock's move minus the market's move.)

### Relative strength
Has it been **beating the market lately** (over the last few weeks)?

---

# Two things examiners love

### Why no raw price?
Because the price number **keeps drifting up over the years** — NVIDIA was ~$20, now it's ~$200. A model that learned "$20 = cheap" is useless once it's $200. So we feed it **percentage changes** instead, which stay in the **same range forever**. (Fancy word: the price is *non-stationary*.)

### Why walk-forward / no leakage?
We only let the model learn from the **past**, then test it on **days it's never seen** — just like real life, where you can't peek at tomorrow. If you let it secretly peek at future data, the score looks amazing but it's **cheating** (called *data leakage*).

---

## 🎤 If you blank, just say:
- **Random Forest** → "400 flowcharts vote, majority wins."
- **XGBoost** → "a chain of trees, each fixing the last one's mistakes."
- **LSTM** → "reads the last 30 days like a story and remembers it."
- **RSI** → "hype meter, 0–100, over 70 = overbought."
- **MACD** → "fast average vs slow average — is it speeding up."
- **Bollinger** → "a lane around the price; narrow lane = big move coming."
- **ATR** → "how much it bounces in a day."
- **OBV** → "is there real buying behind the move."
- **Beta** → "how hard the stock copies the market."
- **VIX** → "the market's fear meter."
- **No raw price** → "price drifts over time, so we use % changes."
