# 🎬 App Demo Script (read off phone)

Live walkthrough of the app. App is freshly opened — nothing trained yet, so the first run builds everything from scratch (good, gives you talking time).

**Target: ~1 minute. Just talk naturally — these are prompts, not a word-for-word read.**

Format: **DO** = what to click · **SAY** = what to say out loud.

---

## ① Open + point at the layout (~10s)

**DO:** App is already open on the **Prediction** tab.

**SAY:**
> "This is the desktop app. Sidebar on the left for configuration, five tabs on the right — prediction, price chart, walk-forward validation, feature importance, and a log."

---

## ② Set it up (~10s)

**DO:** Show the sidebar is set to:
- Ticker **NVDA**
- Start **2023-01-01**, End **today**
- Model **All** · Mode **Classification**
- ✅ Include market context · ✅ Run walk-forward CV

**SAY:**
> "I'll run NVIDIA, all three models, in classification mode — so it predicts up or down for the next trading day. Market context adds SPY and the VIX. I'll also tick walk-forward validation so we can judge how good it really is."

---

## ③ Hit Run — talk while it trains (~20s)

**DO:** Click **Run Analysis**. (It trains from scratch — fill the wait with this.)

**SAY:**
> "Notice the window stays responsive while it works — training runs on a background thread.
> Behind the scenes: it downloads the price data and caches it, builds 30 engineered features — returns, RSI, MACD, Bollinger, plus the market features — then trains Random Forest, XGBoost, and the LSTM.
> The important part: the scaler is fit only on the past data, so no future information leaks into training."

*(If it's still going, add:)*
> "The LSTM takes the longest — it reads the last 30 days as a sequence, so it's a small neural network rather than a tree model."

---

## ④ Prediction tab — the result (~10s)

**DO:** Stay on / return to **Prediction**. Point at the four cards.

**SAY:**
> "Here's the headline: each model's call for the next day, with its confidence. All four lean UP here, but with different conviction — XGBoost is the most confident.
> The bar chart below shows everyone side by side; the dashed line is the 50% indecision mark. The ensemble averages all three into one softer call."

---

## ⑤ Walk-Forward tab — the honest number (~10s)

**DO:** Click **Walk-Forward**.

**SAY:**
> "This is the real measure. Five folds — the training window grows each time, and we test on the next unseen chunk.
> The red dashed line is the 50% coin-flip baseline. The means sit just above it, low-50s — which is exactly the realistic range for daily prediction. Anything claiming 80% would be a red flag for data leakage."

---

## ⑥ Price Chart + Feature Importance — quick flash (~10s)

**DO:** Click **Price Chart**, then **Feature Importance**.

**SAY (Price Chart):**
> "A sanity-check view — NVIDIA's price with its 20- and 50-day moving averages."

**SAY (Feature Importance):**
> "And the transparency piece — exactly which signals each tree model leans on. You can see momentum, volatility, and the market features like Beta and VIX near the top. The model isn't a black box; you can see its reasoning."

---

## ⑦ Close it out (~5s)

**SAY:**
> "So — fetches data, builds features, trains three models, and reports honest, inspectable results. That's the demo."

---

## 🧷 Quick cues (glance card)

| Step | Click | One-liner |
|------|-------|-----------|
| 1 | (Prediction tab) | "sidebar + five tabs" |
| 2 | sidebar | "NVDA, all models, classification, market context, walk-forward" |
| 3 | **Run Analysis** | "responsive · caches data · 30 features · no leakage" |
| 4 | Prediction | "four cards, all UP, XGBoost most confident" |
| 5 | Walk-Forward | "5 folds, 50% baseline, low-50s = realistic" |
| 6 | Price Chart → Feature Importance | "sanity check · which signals matter = transparency" |
| 7 | — | "data → features → models → honest results" |

---

## ⚠️ Notes to self

- Numbers shift slightly each run — say **"around 52%"**, "low-50s", not exact figures.
- If the first run is slow, that's fine — just keep narrating step ③.
- All four cards showing the **same direction** is normal; point out the *confidence* differences instead.
- Don't oversell: "above baseline, realistic, honestly measured" is the right tone.
