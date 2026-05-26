# Stock Predictor - Reference Guide

A multi-model stock prediction system. Three machine-learning models (Random Forest, XGBoost, LSTM) predict whether tomorrow's closing price will be higher or lower than today's, **or** estimate by how much. A PyQt6 desktop GUI ties everything together.

---

## Table of contents

1. [Core concepts (the jargon)](#1-core-concepts-the-jargon)
2. [GUI - what every control and tab does](#2-gui---what-every-control-and-tab-does)
3. [The features (what the models actually look at)](#3-the-features-what-the-models-actually-look-at)
4. [Files in the project](#4-files-in-the-project)
5. [How a single run flows through the code](#5-how-a-single-run-flows-through-the-code)
6. [How to run it](#6-how-to-run-it)

---

## 1. Core concepts (the jargon)

### Classification vs Regression

Both are ways of using machine learning, and you pick which one the app uses with the **Mode** dropdown in the sidebar.

| | Classification | Regression |
|---|---|---|
| **The question** | "Will the price go UP or DOWN tomorrow?" | "By how much will the price move tomorrow?" |
| **The answer** | A label: `0` (down) or `1` (up) + a confidence % | A number: e.g. `+1.42%` or `-0.87%` |
| **The target** | `1` if next close > today's close, else `0` | The log-return (see below) |
| **Metric** | Accuracy (correct labels / total) | MAE, RMSE, and "directional accuracy" |
| **Models used** | `PredictorAgent`, `XGBoostPredictor`, `LSTMPredictor` | `RFRegressorAgent`, `XGBoostRegressorPredictor`, `LSTMRegressor` |

**Why have both?** Classification is easier (just pick up/down) but throws away magnitude info. Regression is harder but more useful - knowing "it'll move +0.1%" vs "it'll move +3%" matters for trading. In practice, regression models often give *worse* up/down accuracy than dedicated classifiers, which is why we keep both.

### Log-return

When you see "log-return" in the app, it means:

```
log_return = ln(tomorrow_close / today_close)
```

It's just a mathematician's way of expressing percent change. The reason we use it instead of `(tomorrow - today) / today`:

- It's symmetric: a log-return of `+0.05` followed by `-0.05` gets you back to where you started; with plain percent change it doesn't.
- Log-returns add up nicely over time, which makes the math cleaner for models.
- For small moves, `log_return ~= percent_change / 100`. So `0.014` is roughly `+1.4%`. The GUI shows both: `+1.42%` on the card, `log-return +0.01410` underneath.

### Walk-forward cross-validation

The naive way to test a model: train on the first 80% of data, test on the last 20%. Problem: that's one number, and it's basically luck - different cutoffs give wildly different results.

**Walk-forward** instead does this:

```
Fold 1: train on rows 0..400,  test on 400..480
Fold 2: train on rows 0..480,  test on 480..560
Fold 3: train on rows 0..560,  test on 560..640
Fold 4: train on rows 0..640,  test on 640..720
Fold 5: train on rows 0..720,  test on 720..end
```

The training window **expands** through time, and each fold tests on a different forward chunk. This mimics how the model would actually be used in production: "use everything I know up to today, predict tomorrow." Five fold scores give a real sense of stability - if four folds score 55% and one scores 65%, the 65% was probably noise.

The red dashed line at 0.5 on the walk-forward chart is the **random baseline** (a coin flip). Anything below that line means the model is worse than guessing for that fold.

### The three models

- **Random Forest** - Many decision trees voting. Robust, no scaling required (we scale anyway for consistency), gives feature importances. Good baseline.
- **XGBoost** - Gradient-boosted trees. Builds trees sequentially, each fixing the previous one's mistakes. Usually the strongest tabular-data model. Also gives feature importances.
- **LSTM** (Long Short-Term Memory) - A neural network designed for sequences. Looks at the last 30 days of features as a sequence and tries to learn temporal patterns. Slower to train, no easy feature importance.

### Ensemble

"Ensemble" = combining all three models. We use **soft voting** for classification (average their predicted probabilities) and a **weighted average** of predicted returns for regression. The idea: each model has different blind spots, so averaging cancels out some of their individual errors. Usually beats any single model on its own.

### Hyperparameter tuning (Optuna)

Each model has knobs (number of trees, depth, learning rate, etc.). Default values are reasonable but rarely optimal. Ticking **Hyperparameter tuning** runs Optuna (https://optuna.org/), which searches for better knob settings by training many small models and keeping the best ones. Slower (minutes), but typically adds 1-3% accuracy.

---

## 2. GUI - what every control and tab does

### Sidebar (left column)

| Control | What it does |
|---|---|
| **Ticker** | Stock symbol to analyze, e.g. `NVDA`, `AAPL`, `TSLA`. Anything Yahoo Finance knows. |
| **Start / End** | Date range for the historical data. Longer = more training data. 1+ year recommended. |
| **Model** | Which model(s) to run: `All` (run every model + ensemble), `Ensemble` (same), or pick one. |
| **Mode** | `Classification` (predict up/down direction) or `Regression` (predict return magnitude). See concepts above. |
| **Include market context (SPY + VIX)** | If checked, downloads SPY (the S&P 500 ETF) and VIX (volatility index) for the same date range and adds 8 extra features about how the broader market is behaving. Almost always helps. |
| **Force retrain** | Normally the app loads previously-trained models from disk to save time. Check this to wipe and retrain from scratch. Required when you change tickers, date ranges, mode, or toggle market context. |
| **Hyperparameter tuning (Optuna)** | Runs ~25 trials of Optuna on RF and XGBoost to find better hyperparameters. Slow but improves accuracy. Only affects classification mode currently. |
| **Run walk-forward CV after analysis** | After the main prediction, also runs a 5-fold walk-forward cross-validation and shows the per-fold scores. Slow but the *real* measure of how good the model is. |
| **Run Analysis** | Kicks everything off. The training runs on a background thread so the GUI stays responsive. |

### Tab 1 - Prediction

The headline output. Four colored cards (Random Forest, XGBoost, LSTM, Ensemble) show the latest prediction:

- **Classification mode**: `UP` (green) or `DOWN` (red), with a confidence percentage underneath. Confidence is the model's predicted probability for the class it picked. 51% = barely sure, 90% = very sure.
- **Regression mode**: predicted percent change in green or red, with the raw log-return underneath.

Below the cards: a horizontal bar chart showing every model's output side-by-side. In classification mode each bar is the model's probability of UP (the dashed line at 50% is the indecision threshold). In regression mode each bar is the predicted return percentage.

### Tab 2 - Price Chart

The ticker's historical close price with two moving averages overlaid:

- **SMA 20** (orange) - average of the last 20 days. Reacts quickly.
- **SMA 50** (purple) - average of the last 50 days. Slower, smoother.

Useful for sanity-checking: if the line shoots up and the model says DOWN, you can see the regime change with your own eyes.

### Tab 3 - Walk-Forward

Only populated when you tick "Run walk-forward CV". Bar chart with 5 folds x 2 models (RF and XGBoost). Each bar shows the model's accuracy on that fold. The red dashed line at 0.5 is random-guess baseline.

The mean is shown in the legend - that's the headline number, *not* the single holdout accuracy from the Prediction tab. A mean of 0.55 with low variance across folds is a much better model than a 0.65 holdout with folds ranging from 0.40 to 0.70.

In regression mode this becomes "directional accuracy" - how often the regressor got the up/down sign right (sign of predicted return matches sign of actual return).

### Tab 4 - Feature Importance

Horizontal bar charts showing which features each tree-based model relies on most. One panel per model (RF, XGBoost). Top 12 features only.

Higher bar = the model uses that feature more to make decisions. Useful for:

- Spotting whether the model is leaning on something sensible (e.g. recent returns, momentum) or something noisy.
- Comparing RF vs XGBoost - they often weight features very differently.

LSTM and Ensemble don't appear here because neural-net and ensemble feature importances aren't directly comparable.

### Tab 5 - Log

Plain text log of what the app is doing: data fetched, features built, training progress, errors. If something goes wrong, the full error traceback shows up here.

---

## 3. The features (what the models actually look at)

When you run the app, the raw OHLCV data (Open / High / Low / Close / Volume) is **not** fed into the models directly. Instead, the preprocessor builds 22 *engineered features* - and 8 more if "Include market context" is on, for 30 total.

### The 22 base features (from the ticker alone)

| Feature | Meaning |
|---|---|
| `Return_1d` | Today's return: `(close - prev_close) / prev_close` |
| `Return_5d` | 5-day return |
| `Return_10d` | 10-day return |
| `LogReturn_1d` | `ln(close / prev_close)` |
| `Volatility_5d` | Std-dev of 1d returns over last 5 days |
| `Volatility_10d` | Same over 10 days |
| `Volatility_20d` | Same over 20 days |
| `RSI_14` | Relative Strength Index over 14 days. 0-100. Above 70 = "overbought", below 30 = "oversold". |
| `MACD` | Moving Average Convergence Divergence. Difference between 12-day and 26-day exponential moving averages. |
| `MACD_Signal` | 9-day EMA of MACD. |
| `MACD_Hist` | MACD - MACD_Signal. Histogram. Positive = bullish momentum. |
| `BB_Position` | Where the close sits inside the Bollinger Bands (0 = at lower band, 1 = at upper band). |
| `BB_Width` | How wide the bands are. Wide = high volatility. |
| `ATR_14_Norm` | Average True Range over 14 days, normalized by close price. Volatility measure. |
| `OBV_Norm` | On-Balance Volume (cumulative signed volume), normalized as a z-score. |
| `Volume_Ratio` | Today's volume / 20-day average volume. >1 = unusually busy day. |
| `Close_SMA10_Ratio` | Close / 10-day simple moving average. |
| `Close_SMA50_Ratio` | Close / 50-day SMA. |
| `SMA10_SMA50_Ratio` | 10-day SMA / 50-day SMA. Trend signal - golden cross / death cross style. |
| `Momentum_10d` | `close / close_10d_ago - 1`. |
| `Stoch_K` | Stochastic %K oscillator over 14 days. 0-100. |
| `Stoch_D` | 3-day SMA of %K. |

**Why no raw `Close` price?** Raw close is *non-stationary* - it drifts up over years. A model trained when NVDA was $200 won't generalize to NVDA at $1000. Returns, ratios, and oscillators stay in the same numeric range across all time periods.

### The 8 market-context features (when SPY + VIX are included)

| Feature | Meaning |
|---|---|
| `SPY_Return_1d` | S&P 500's daily return. |
| `SPY_Return_5d` | S&P 500's 5-day return. |
| `VIX_Level` | Current VIX value. High = market is scared. |
| `VIX_Change_1d` | VIX's daily change. |
| `VIX_MA20_Ratio` | Current VIX / 20-day mean. >1 = elevated fear. |
| `Excess_Return_1d` | Ticker's return - SPY's return. Did this stock beat the market today? |
| `RelStrength_20d` | 20-day cumulative ticker return / same for SPY. |
| `Beta_60d` | 60-day rolling beta of the ticker against SPY. How aggressively does this stock move relative to the market? |

---

## 4. Files in the project

```
goodlic/
  gui_qt.py              <- PyQt6 desktop GUI (the main entry point)
  main.py                <- Command-line version, useful for batch training
  requirements.txt       <- Python dependencies
  README.md              <- This file
  data/                  <- Cached CSV downloads from Yahoo Finance
  models/                <- All saved model artifacts, one folder per model
    rf/                    Random Forest
      classifier.pkl, classifier_scaler.pkl, classifier_features.json
      regressor.pkl,  regressor_scaler.pkl,  regressor_features.json
    xgb/                   XGBoost (same layout)
    lstm/                  LSTM (.pth instead of .pkl for the model file)
  src/
    paths.py             <- Central path helper - all model paths defined here
    data_loader.py       <- Downloads OHLCV from Yahoo Finance + SPY/VIX
    preprocessor.py      <- Builds the 22/30 engineered features + targets
    model.py             <- Random Forest classifier
    xgboost_model.py     <- XGBoost classifier
    lstm_model.py        <- LSTM neural-net classifier
    regressors.py        <- RF / XGB / LSTM regressor versions
    ensemble.py          <- Soft-voting ensembles (classification + regression)
```

For each model the three files in its folder are:
- **`<task>.pkl`** / **`<task>.pth`** - the trained model itself (joblib pickle for sklearn/xgboost, torch state dict for LSTM).
- **`<task>_scaler.pkl`** - the `StandardScaler` fit on the training slice. Predict applies it to incoming data so the live features match the training distribution.
- **`<task>_features.json`** - the list of feature column names this model was trained on, in order. Prediction reads this and slices the input DataFrame to exactly these columns. This is what lets you toggle "Include market context" on/off without crashes: each saved model knows whether it expects 22 or 30 features.

### `gui_qt.py` - the desktop application

- **`AnalysisWorker`** - Runs all the heavy lifting (downloading data, training, predicting) on a background `QThread` so the UI doesn't freeze. Emits `progress`, `finished`, and `failed` signals.
- **`PredictionCard`** - The four colored cards on the Prediction tab. Has `update_result()` for classification and `update_return()` for regression.
- **`MplWidget`** - A thin wrapper that embeds a matplotlib chart inside a Qt widget.
- **`MainWindow`** - Lays out the sidebar + tabs and wires up the worker.
- **`apply_mpl_dark()`** - Sets matplotlib's default style to match the dark theme.
- **`DARK_QSS`** - The Qt stylesheet (CSS-like) for the dark theme.

### `main.py` - command-line trainer

A script you can run from the terminal:

```
python main.py --ticker NVDA --start 2020-01-01 --end 2024-12-31 --tune --walk-forward
```

Useful for batch experimentation without firing up the GUI. Doesn't currently support regression mode (only classification).

### `src/data_loader.py` - fetching raw data

- **`DataLoader`** - Downloads OHLCV (Open/High/Low/Close/Volume) for a single ticker from Yahoo Finance via the `yfinance` library. Caches the CSV in `data/` so repeated runs don't re-download.
- **`MarketContextLoader`** - Convenience wrapper that fetches SPY and ^VIX for the same date range, returning a dict.

### `src/preprocessor.py` - feature engineering

The most important file for understanding model accuracy. Takes raw OHLCV in, produces a feature matrix `X` and a target vector `y`.

- **`BASE_FEATURES`** - list of 22 features that come from the ticker alone.
- **`MARKET_FEATURES`** - list of 8 features that come from SPY + VIX (added only if market context is set).
- **`add_technical_indicators()`** - Computes everything (RSI, MACD, Bollinger, ATR, OBV, momentum, etc.) and drops any rows with NaN (which happens at the beginning where rolling-window features can't yet be computed).
- **`prepare_data_for_training()`** - Returns `(X, y)` where `y` is the classification target: `1` if tomorrow's close > today's, `0` otherwise.
- **`prepare_data_for_regression()`** - Returns `(X, y)` where `y` is the next-day log-return.
- **`latest_features()`** - Returns just the most recent row, used for live prediction.
- **`walk_forward_splits()`** - Generator that yields `(train_indices, test_indices)` pairs for walk-forward CV.

### `src/model.py` - Random Forest classifier

- **`PredictorAgent.train(X, y, tune=False)`** - Splits data 80/20 chronologically, fits a `StandardScaler` on the train slice **only** (no leakage), trains a `RandomForestClassifier` with `class_weight="balanced"` (handles uneven up/down distribution), saves model + scaler + feature list to disk.
- **`walk_forward_score(X, y, n_splits=5)`** - Runs walk-forward CV and returns the list of per-fold accuracies.
- **`predict(features)`** - Loads the saved model on demand. Accepts a DataFrame (it'll slice to the saved feature columns) or a numpy array.
- **`_tune()`** - Internal helper that runs Optuna to find better hyperparameters.

### `src/xgboost_model.py` - XGBoost classifier

Same interface as `PredictorAgent` but using `xgb.XGBClassifier`. Handles class imbalance via `scale_pos_weight` (XGBoost's equivalent of `class_weight`). Has `get_feature_importance()` which the Feature Importance tab calls.

### `src/lstm_model.py` - LSTM neural-net classifier

- **`LSTMNetwork`** - The PyTorch module: a 2-layer LSTM (96 hidden units) -> linear head -> logit. We use `BCEWithLogitsLoss` (binary cross-entropy with logits) and apply sigmoid at predict time.
- **`LSTMPredictor.train(df)`** - Builds 30-day sliding-window sequences from the feature DataFrame. **Critical**: the `StandardScaler` is fit on the training slice only, then applied to both train and test (no future leakage). Uses `pos_weight` to handle class imbalance, gradient clipping for stability, early stopping based on validation loss.
- **`predict(df)`** - Takes the last 30 days of features, scales, runs the LSTM, returns `(class, [p_down, p_up])`.

### `src/regressors.py` - regression versions of the three models

Mirrors the structure of the classifiers but predicts continuous log-returns:

- **`RFRegressorAgent`** - `RandomForestRegressor`, MSE loss implicitly. Metrics: MAE, RMSE, directional accuracy.
- **`XGBoostRegressorPredictor`** - `XGBRegressor` with RMSE eval metric.
- **`LSTMRegressor`** - Same architecture as the classifier but with `MSELoss` and no sigmoid at the output.
- **`_directional_accuracy()`** - Helper: how often did the predicted return have the same sign as the actual return? This is what walk-forward CV reports for regressors, because raw MAE is hard to interpret without context.

### `src/ensemble.py` - combining all three models

- **`EnsemblePredictor`** (classification) - Loads all three trained classifiers, averages their predicted class probabilities (soft voting), picks the highest. Weights can be uniform or set proportional to each model's walk-forward accuracy via `set_weights()`.
- **`EnsembleRegressor`** - Weighted average of the three regressors' predicted log-returns.

---

## 5. How a single run flows through the code

When you hit **Run Analysis** in classification mode with market context on:

1. `MainWindow._on_run()` reads the sidebar controls and creates an `AnalysisWorker` on a `QThread`.
2. `AnalysisWorker.run()` calls `DataLoader.get_data()` to fetch the ticker's OHLCV (from cache if available).
3. `MarketContextLoader.get_market_data()` fetches SPY and VIX.
4. `DataPreprocessor.set_market_context(market)` + `add_technical_indicators()` builds the 30-feature DataFrame, dropping warm-up rows.
5. `prepare_data_for_training()` returns `X, y` for classification.
6. For each selected model:
   - If no saved model exists or "Force retrain" is on, call `model.train(X, y)`. This scales, splits chronologically, fits, saves to disk.
   - Call `model.predict(latest)` where `latest` is the most recent feature row. Returns `(prediction, probabilities)`.
7. If "Ensemble" is selected, `EnsemblePredictor` loads all three, soft-votes, returns the combined result.
8. If "Walk-forward CV" is ticked, call `walk_forward_score()` on each model.
9. Worker emits `finished` with a results dict.
10. `MainWindow._on_finished()` updates the prediction cards, redraws all four matplotlib charts, logs the summary.

In regression mode, step 5 swaps to `prepare_data_for_regression()` and step 6 uses the regressor classes from `src/regressors.py`.

---

## 6. How to run it

```bash
# install dependencies
pip install -r requirements.txt

# launch the GUI
python gui_qt.py

# or use the CLI for batch training
python main.py --ticker NVDA --start 2020-01-01 --end 2024-12-31 --walk-forward
```

**First run** trains all three models from scratch (takes 30s-2min depending on date range and hardware). Subsequent runs reuse the cached models unless you tick **Force retrain**.

**When to force retrain:**

- You changed the ticker.
- You changed the date range significantly.
- You toggled "Include market context" on or off (feature count changes).
- You switched between Classification and Regression (different model files).
- You want fresh hyperparameter tuning.

---

## A note on accuracy expectations

Daily stock direction prediction is a notoriously hard problem. Realistic accuracy for a model like this is **52-58%** in walk-forward CV - meaningfully above 50% (random) but well short of a "money printer". If you ever see 70%+ on a small holdout, suspect data leakage or overfitting before you celebrate.

Walk-forward results across multiple folds with low variance is the gold standard. A single 80/20 holdout giving 65% is much less convincing than 5 folds averaging 55%.
