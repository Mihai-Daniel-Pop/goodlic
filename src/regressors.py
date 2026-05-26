"""
Regression versions of the three models. Target is next-day log-return.

Returned values from predict() are always log-returns. Convert to
percentage via (exp(r) - 1) * 100.

Each regressor exposes the same surface as its classification counterpart:
    train(X, y) -> {'mae', 'rmse', 'directional_accuracy'}
    walk_forward_score(X, y, n_splits=5) -> list of directional accuracies
    predict(features) -> predicted log-return (float)
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from src.paths import lstm_paths, rf_paths, xgb_paths
from src.preprocessor import DataPreprocessor


def _directional_accuracy(y_true, y_pred):
    """Fraction of test points where sign(prediction) == sign(actual)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(((y_true >= 0) == (y_pred >= 0)).mean())


# --------------------------- RF regressor ---------------------------

class RFRegressorAgent:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = list(DataPreprocessor.BASE_FEATURES)
        paths = rf_paths("regressor")
        self.model_path = paths["model"]
        self.scaler_path = paths["scaler"]
        self.features_path = paths["features"]

    def _default_model(self, **overrides):
        params = dict(
            n_estimators=400, max_depth=12, min_samples_split=10,
            min_samples_leaf=3, max_features="sqrt", n_jobs=-1, random_state=42,
        )
        params.update(overrides)
        return RandomForestRegressor(**params)

    def train(self, X, y, verbose=True):
        if isinstance(X, pd.DataFrame):
            self.feature_columns = list(X.columns)
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)

        split = int(len(X_arr) * 0.8)
        X_train = self.scaler.fit_transform(X_arr[:split])
        X_test = self.scaler.transform(X_arr[split:])
        y_train, y_test = y_arr[:split], y_arr[split:]

        self.model = self._default_model()
        self.model.fit(X_train, y_train)

        preds = self.model.predict(X_test)
        metrics = {
            "mae": float(mean_absolute_error(y_test, preds)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "directional_accuracy": _directional_accuracy(y_test, preds),
        }
        if verbose:
            print(f"RF regressor — MAE={metrics['mae']:.5f}  "
                  f"RMSE={metrics['rmse']:.5f}  "
                  f"DirAcc={metrics['directional_accuracy']:.4f}")

        joblib.dump(self.model, self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        with open(self.features_path, "w") as fh:
            json.dump(self.feature_columns, fh)
        return metrics

    def walk_forward_score(self, X, y, n_splits=5, verbose=True):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        scores = []
        for fold, (tr, te) in enumerate(
            DataPreprocessor.walk_forward_splits(len(X_arr), n_splits=n_splits)
        ):
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X_arr[tr])
            Xte = scaler.transform(X_arr[te])
            m = self._default_model()
            m.fit(Xtr, y_arr[tr])
            preds = m.predict(Xte)
            da = _directional_accuracy(y_arr[te], preds)
            scores.append(da)
            if verbose:
                print(f"  RFReg fold {fold+1}: dir-acc={da:.4f}")
        return scores

    def _ensure_loaded(self):
        if self.model is not None:
            return True
        if not os.path.exists(self.model_path):
            return False
        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        with open(self.features_path) as fh:
            self.feature_columns = json.load(fh)
        return True

    def predict(self, features):
        if not self._ensure_loaded():
            return None
        if isinstance(features, pd.DataFrame):
            features = features[self.feature_columns].values
        X = self.scaler.transform(np.asarray(features))
        return float(self.model.predict(X)[0])


# --------------------------- XGB regressor ---------------------------

class XGBoostRegressorPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = list(DataPreprocessor.BASE_FEATURES)
        paths = xgb_paths("regressor")
        self.model_path = paths["model"]
        self.scaler_path = paths["scaler"]
        self.features_path = paths["features"]

    def _default_model(self, **overrides):
        params = dict(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.0, reg_lambda=1.0, min_child_weight=2,
            random_state=42, eval_metric="rmse", tree_method="hist", n_jobs=-1,
        )
        params.update(overrides)
        return xgb.XGBRegressor(**params)

    def train(self, X, y, verbose=True):
        if isinstance(X, pd.DataFrame):
            self.feature_columns = list(X.columns)
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)

        split = int(len(X_arr) * 0.8)
        X_train = self.scaler.fit_transform(X_arr[:split])
        X_test = self.scaler.transform(X_arr[split:])
        y_train, y_test = y_arr[:split], y_arr[split:]

        self.model = self._default_model()
        self.model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        preds = self.model.predict(X_test)
        metrics = {
            "mae": float(mean_absolute_error(y_test, preds)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "directional_accuracy": _directional_accuracy(y_test, preds),
        }
        if verbose:
            print(f"XGB regressor — MAE={metrics['mae']:.5f}  "
                  f"RMSE={metrics['rmse']:.5f}  "
                  f"DirAcc={metrics['directional_accuracy']:.4f}")

        joblib.dump(self.model, self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        with open(self.features_path, "w") as fh:
            json.dump(self.feature_columns, fh)
        return metrics

    def walk_forward_score(self, X, y, n_splits=5, verbose=True):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        scores = []
        for fold, (tr, te) in enumerate(
            DataPreprocessor.walk_forward_splits(len(X_arr), n_splits=n_splits)
        ):
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X_arr[tr])
            Xte = scaler.transform(X_arr[te])
            m = self._default_model()
            m.fit(Xtr, y_arr[tr], verbose=False)
            preds = m.predict(Xte)
            da = _directional_accuracy(y_arr[te], preds)
            scores.append(da)
            if verbose:
                print(f"  XGBReg fold {fold+1}: dir-acc={da:.4f}")
        return scores

    def _ensure_loaded(self):
        if self.model is not None:
            return True
        if not os.path.exists(self.model_path):
            return False
        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        with open(self.features_path) as fh:
            self.feature_columns = json.load(fh)
        return True

    def predict(self, features):
        if not self._ensure_loaded():
            return None
        if isinstance(features, pd.DataFrame):
            features = features[self.feature_columns].values
        X = self.scaler.transform(np.asarray(features))
        return float(self.model.predict(X)[0])

    def get_feature_importance(self):
        if not self._ensure_loaded():
            return None
        return self.model.feature_importances_


# --------------------------- LSTM regressor ---------------------------

class _LSTMRegNetwork(nn.Module):
    def __init__(self, input_size, hidden_size=96, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class LSTMRegressor:
    def __init__(self, sequence_length=30):
        self.sequence_length = sequence_length
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = list(DataPreprocessor.BASE_FEATURES)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        paths = lstm_paths("regressor")
        self.model_path = paths["model"]
        self.scaler_path = paths["scaler"]
        self.features_path = paths["features"]

    def _build_sequences(self, X, y=None):
        seqs, targets = [], []
        for i in range(self.sequence_length, len(X)):
            seqs.append(X[i - self.sequence_length:i])
            if y is not None:
                targets.append(y[i])
        seqs = np.array(seqs)
        if y is not None:
            return seqs, np.array(targets)
        return seqs

    def _ensure_loaded(self):
        if self.model is not None:
            return True
        if not os.path.exists(self.model_path):
            return False
        if os.path.exists(self.features_path):
            with open(self.features_path) as fh:
                self.feature_columns = json.load(fh)
        self.model = _LSTMRegNetwork(input_size=len(self.feature_columns)).to(self.device)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        self.scaler = joblib.load(self.scaler_path)
        return True

    def train(self, df, epochs=80, batch_size=32, learning_rate=1e-3, verbose=True):
        available = [c for c in (list(DataPreprocessor.BASE_FEATURES) + list(DataPreprocessor.MARKET_FEATURES))
                     if c in df.columns]
        if not available:
            raise ValueError("DataFrame is missing engineered features.")
        self.feature_columns = available

        data = df[self.feature_columns].copy()
        next_close = df["Close"].shift(-1)
        target = np.log(next_close / df["Close"]).values  # log return
        data = data.iloc[:-1].values
        target = target[:-1]

        split = int(len(data) * 0.8)
        Xtr_raw, Xte_raw = data[:split], data[split:]
        ytr, yte = target[:split], target[split:]

        Xtr_s = self.scaler.fit_transform(Xtr_raw)
        Xte_s = self.scaler.transform(Xte_raw)

        Xtr_seq, ytr_seq = self._build_sequences(Xtr_s, ytr)
        Xte_seq, yte_seq = self._build_sequences(Xte_s, yte)
        if len(Xtr_seq) == 0:
            raise ValueError("Not enough training data for sequence_length="
                             f"{self.sequence_length}")

        Xtr_t = torch.FloatTensor(Xtr_seq).to(self.device)
        ytr_t = torch.FloatTensor(ytr_seq).unsqueeze(1).to(self.device)
        Xte_t = torch.FloatTensor(Xte_seq).to(self.device)
        yte_t = torch.FloatTensor(yte_seq).unsqueeze(1).to(self.device)

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(Xtr_t, ytr_t),
            batch_size=batch_size, shuffle=True,
        )

        self.model = _LSTMRegNetwork(input_size=Xtr_t.shape[2]).to(self.device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        best, patience_counter, patience = float("inf"), 0, 12
        for epoch in range(epochs):
            self.model.train()
            ep_loss = 0.0
            for bx, by in loader:
                optimizer.zero_grad()
                pred = self.model(bx)
                loss = criterion(pred, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item()

            self.model.eval()
            with torch.no_grad():
                val_loss = criterion(self.model(Xte_t), yte_t).item()
            scheduler.step(val_loss)

            if val_loss < best:
                best = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), self.model_path)
            else:
                patience_counter += 1
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}  train={ep_loss/len(loader):.6f}  val={val_loss:.6f}")
            if patience_counter >= patience:
                break

        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        with torch.no_grad():
            preds = self.model(Xte_t).cpu().numpy().ravel()
        metrics = {
            "mae": float(mean_absolute_error(yte_seq, preds)),
            "rmse": float(np.sqrt(mean_squared_error(yte_seq, preds))),
            "directional_accuracy": _directional_accuracy(yte_seq, preds),
        }

        joblib.dump(self.scaler, self.scaler_path)
        with open(self.features_path, "w") as fh:
            json.dump(self.feature_columns, fh)
        return metrics

    def predict(self, df):
        if not self._ensure_loaded():
            return None
        data = df[self.feature_columns].tail(self.sequence_length)
        if len(data) < self.sequence_length:
            return None
        scaled = self.scaler.transform(data.values)
        x = torch.FloatTensor(scaled).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return float(self.model(x).cpu().numpy().ravel()[0])
