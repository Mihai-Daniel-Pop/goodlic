# Cheat Sheet — Every Term in the Presentation

Quick reference for every acronym, indicator, model, and methodology term that appears in the 5-minute script. Use it before recording, or as a Q&A safety net.

---

## 1. Market data terms

### OHLCV
**Open, High, Low, Close, Volume.** The five numbers that summarize one trading day.
- **Open** — price at the start of the trading session.
- **High** — highest price reached that day.
- **Low** — lowest price reached that day.
- **Close** — final price when the market closes (the most "important" number).
- **Volume** — number of shares that changed hands.
- *Why it matters*: raw input the system downloads from yfinance for every ticker.

### SPY
ETF that tracks the **S&P 500** — the 500 largest US public companies. People treat SPY's price as a proxy for "the US stock market."
- *In our app*: feature `SPY_Return_1d` tells the model what the broader market did today. Useful because individual stocks rarely move against the whole market.

### VIX
**CBOE Volatility Index** — also called the "fear index." A number (typically 12–35) that estimates how much the S&P 500 is expected to swing over the next 30 days. Derived from options prices.
- Low VIX (≈12): calm market.
- High VIX (≈35+): panic. Investors are paying a lot for insurance.
- *In our app*: features `VIX_Level`, `VIX_Change_1d`, `VIX_MA20_Ratio`.

### Beta
How aggressively a stock moves relative to the market. β=1 → moves like SPY. β=2 → moves twice as hard. β=0.5 → half as hard.
- *In our app*: `Beta_60d` = rolling 60-day beta of the ticker vs SPY.

---

## 2. Technical indicators

### RSI — Relative Strength Index
A 0–100 oscillator measuring momentum. Computed over 14 days as `100 − 100/(1 + average_gain/average_loss)`.
- **>70**: "overbought" — strong recent buying, might pull back.
- **<30**: "oversold" — strong recent selling, might bounce.
- *Why it's useful*: captures speed/magnitude of recent price changes, not just direction.

### MACD — Moving Average Convergence Divergence
A trend-and-momentum indicator. Three numbers:
- **MACD line** = 12-day EMA − 26-day EMA of close price.
- **Signal line** = 9-day EMA of MACD line.
- **Histogram** = MACD − Signal. Positive bars = bullish momentum, negative = bearish.

When the MACD line crosses above the signal line, traditionally a buy signal. Below = sell.
- *EMA* = Exponential Moving Average. Weighted average that puts more weight on recent days.

### Bollinger Bands
Three lines drawn on a chart:
- **Middle band** = 20-day simple moving average (SMA).
- **Upper band** = middle + 2 × standard deviation.
- **Lower band** = middle − 2 × standard deviation.

Price spends most of its time inside the bands. Touching upper = stretched high. Touching lower = stretched low. Bands narrow (squeeze) = low volatility, big move often follows.
- *In our app*: `BB_Position` (0 = at lower band, 1 = at upper), `BB_Width` (how wide the bands are).

### ATR — Average True Range
Average size of daily price movement over 14 days. Pure volatility measure.
- High ATR: stock swings a lot per day.
- Low ATR: stock barely moves.
- *In our app*: `ATR_14_Norm` = ATR / close price, so it's comparable across stocks with different prices.

### OBV — On-Balance Volume
A running cumulative total. Each day:
- If price closed up → add today's volume.
- If price closed down → subtract today's volume.

Used to confirm price trends with volume. Rising price + rising OBV = healthy. Rising price + flat OBV = suspicious.

### Momentum
How fast price has moved over a given window. `Momentum_10d = close / close_10_days_ago − 1`.
- Positive = trending up.
- Negative = trending down.
- *Stochastic %K / %D*: another momentum indicator. Measures where today's close sits inside the high–low range of the last 14 days.

### Returns
Percent change in price.
- `Return_1d = (today's close − yesterday's close) / yesterday's close`.
- We compute 1-day, 5-day, and 10-day returns as features.

### Log-return
`ln(today / yesterday)`. A mathematician's flavor of percent change. For small moves, log-return ≈ percent / 100. We use it as the regression target because it has nicer math properties (symmetric, additive over time).

### Volatility
Standard deviation of daily returns over a window. High value = price has been swinging a lot lately.
- *In our app*: `Volatility_5d`, `_10d`, `_20d`.

---

## 3. The three models

### Random Forest (RF)
- Many small decision trees, each trained on a random subset of data and features.
- Each tree gives a vote. The forest's answer = majority vote (classification) or average (regression).
- **Strengths**: robust, easy to interpret, gives feature importances out of the box.
- **Weaknesses**: doesn't capture sequential time-order structure.
- *In our app*: 400 trees, max depth 12, class-weight balanced.

### XGBoost (eXtreme Gradient Boosting)
- Decision trees trained **sequentially**, each fixing the errors of the previous ones.
- Tree 1 makes mistakes → tree 2 learns to predict those mistakes → tree 3 predicts the remaining mistakes → repeat 400 times.
- Final prediction = sum of all trees' contributions.
- **Strengths**: typically the strongest model on tabular data. Built-in regularization.
- **Weaknesses**: more sensitive to hyperparameters.
- *In our app*: 400 trees, depth 5, learning rate 0.05, `scale_pos_weight` for class imbalance.

### LSTM — Long Short-Term Memory
A recurrent neural network with internal **memory**. Three "gates":
- **Forget gate**: how much of the existing memory to erase.
- **Input gate**: how much of the new input to write.
- **Output gate**: how much memory to expose right now.

Each gate is a tiny neural network that outputs a number between 0 and 1.
- **Strengths**: can learn patterns across time (e.g. "RSI climbing while volume falling").
- **Weaknesses**: needs more data, harder to interpret, no feature importance.
- *In our app*: 30-day input window, 2 stacked LSTM layers, 96 hidden units, dropout 0.3, BCE-with-logits loss for classification.

### Ensemble — Soft voting
Run all three models, average their predicted probabilities, take the higher one as the final answer. Each model has different blind spots; averaging usually beats any single model.
- *In our app*: equal weights by default, but can be weighted by walk-forward accuracy.

---

## 4. ML methodology terms

### Classification vs Regression
- **Classification**: predict a label (UP / DOWN).
- **Regression**: predict a number (next-day log-return, e.g. `+0.014`).
- App supports both via the **Mode** dropdown.

### Feature
A column in the training data. The model sees one row = one day = ~30 numbers (the features). Examples: `RSI_14`, `MACD_Hist`, `VIX_Level`.

### Stationary feature
A feature whose statistical distribution doesn't drift over time. Returns and ratios are stationary; raw prices aren't (NVDA was $200, now it's $1000+).
- *Why it matters*: models trained on non-stationary data don't generalize to new time periods.

### Engineered features
Features we compute from raw OHLCV rather than feeding raw data. Indicators (RSI, MACD, etc.) and ratios are engineered features.

### Scaling / StandardScaler
Transform each feature to have mean=0, std=1. Helps the LSTM and (less critically) the trees. **Crucially**, the scaler is fit on the *training slice only* — fitting on the full series leaks future info into training.

### Chronological 80/20 split
Take the first 80% of days as training data, the last 20% as test data. **No shuffling** — order matters in time series.

### Walk-forward cross-validation
Instead of one fixed 80/20 split, run 5 splits with an expanding training window:
- Fold 1: train on first 50%, test on next 10%.
- Fold 2: train on first 60%, test on next 10%.
- … and so on through fold 5.

Mean accuracy across folds is far more reliable than a single holdout number.

### Data leakage
When information from the test/future accidentally leaks into the training set. Common causes:
- Fitting the scaler on the full series.
- Shuffling time-series data before splitting.
- Using "tomorrow's" indicators as today's features.

Leakage makes accuracy look great on paper and fail in production. We avoid it explicitly.

### Class imbalance
When one class (UP days vs DOWN days) is more common than the other. Handled via `class_weight="balanced"` (RF), `scale_pos_weight` (XGBoost), and `pos_weight` in BCE loss (LSTM).

### Early stopping
Stop training when validation loss hasn't improved for N epochs. Saves time and prevents overfitting. We use patience=12 in the LSTM.

### Overfitting
Model memorizes the training data instead of learning patterns. Symptom: training accuracy is high, test accuracy is low.

### Hyperparameter
A model setting you choose before training (number of trees, learning rate, depth, etc.). Not learned from data. **Optuna** is a library that searches for good hyperparameter values.

### Soft voting vs hard voting
- **Hard voting**: each model votes UP or DOWN, majority wins.
- **Soft voting**: each model gives a probability of UP, we average the probabilities. Captures confidence; usually better.

---

## 5. Metrics

### Accuracy
For classification: fraction of correct predictions. **0.5 is random guessing** for binary up/down.

### Confidence
For a classifier: the predicted probability for the chosen class. A 51% UP call is barely confident; a 90% UP call is very confident.

### MAE — Mean Absolute Error
Average of `|predicted − actual|`. Regression metric. Same units as the target.

### RMSE — Root Mean Squared Error
Square root of average squared error. Punishes large mistakes more than MAE.

### Directional accuracy
For regression: fraction of predictions where `sign(predicted return) == sign(actual return)`. This is what we use for the regression walk-forward chart.

---

## 6. Tools & libraries

- **yfinance** — Python wrapper around Yahoo Finance for downloading OHLCV. Free, no API key.
- **Alpha Vantage / Quandl** — alternative financial-data APIs (mentioned in thesis but not used).
- **pandas** — DataFrame library for tabular data manipulation.
- **NumPy** — fast numerical arrays.
- **scikit-learn** — classical ML library: RandomForest, scalers, metrics.
- **XGBoost** — separate library for gradient boosting.
- **PyTorch** — deep-learning framework; used for the LSTM.
- **Optuna** — hyperparameter optimization library.
- **PyQt6** — Python bindings for Qt; what the GUI is built with.
- **matplotlib** — charts inside the GUI.

---

## 7. App-specific terms

- **Force retrain** — wipe saved models and train from scratch.
- **Market context** — toggle that downloads SPY + VIX and adds 8 more features.
- **Model dropdown values** — `All` runs every model + ensemble; `Ensemble` runs all three then averages; or pick one specifically.
- **`*_features.json`** — saved list of column names a model was trained on, so prediction slices the live data to the right columns.

---

## Q&A safety net — likely questions

**"Why these three models specifically?"**
RF is a robust baseline that gives feature importances. XGBoost is the strongest tabular-data model on most benchmarks. LSTM brings sequential modeling. Together they cover three different ways of looking at the same data, which is why the ensemble usually beats any single one.

**"Why 52–58% accuracy and not higher?"**
Daily stock direction is nearly efficient — most predictable patterns have been arbitraged away by professionals. Anything significantly above 50% is meaningful. Reported accuracies of 80%+ in stock-prediction papers usually involve leakage, lookahead bias, or unrealistic backtesting.

**"Why not use sentiment / news data?"**
Listed as future work. Sentiment requires a separate NLP pipeline (news scraping + LLM classification) which was out of scope for the time budget.

**"Why classification *and* regression?"**
Classification is easier to evaluate but throws away magnitude. Regression preserves magnitude but the up/down accuracy of a regression model is typically lower than a dedicated classifier. Supporting both lets the user pick the right tool for the question.

**"What's the difference between this and just buying the index?"**
Nothing yet — this is a research/educational prototype. To turn it into a trading strategy you'd need a backtester, transaction-cost modeling, position sizing, and risk management. That's future work.

**"Walk-forward gave 53% — is that even useful?"**
At 53% you'd still need favorable transaction costs and tight risk management for it to be profitable. The point of the project isn't to print money — it's to demonstrate the methodology cleanly with no leakage, which is the harder part of the problem.
