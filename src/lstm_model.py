import json
import os

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.paths import lstm_paths
from src.preprocessor import DataPreprocessor


class LSTMNetwork(nn.Module):
    def __init__(self, input_size, hidden_size=96, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])  # logits


class LSTMPredictor:
    def __init__(self, sequence_length=30):
        self.sequence_length = sequence_length
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = list(DataPreprocessor.BASE_FEATURES)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        paths = lstm_paths("classifier")
        self.model_path = paths["model"]
        self.scaler_path = paths["scaler"]
        self.features_path = paths["features"]

    # ---------- helpers ----------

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
        input_size = len(self.feature_columns)
        self.model = LSTMNetwork(input_size=input_size).to(self.device)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        self.scaler = joblib.load(self.scaler_path)
        return True

    # ---------- training ----------

    def train(self, df, epochs=80, batch_size=32, learning_rate=1e-3, verbose=True):
        """
        Train on engineered features. Scaler is fit on TRAIN ONLY (no leakage).
        Returns dict with metrics.
        """
        # Use whichever features the dataframe carries (subset of all known)
        available = [c for c in (list(DataPreprocessor.BASE_FEATURES) + list(DataPreprocessor.MARKET_FEATURES))
                     if c in df.columns]
        if not available:
            raise ValueError("DataFrame is missing engineered features. "
                             "Run DataPreprocessor.add_technical_indicators() first.")
        self.feature_columns = available

        data = df[self.feature_columns].copy()
        target = (df["Close"].shift(-1) > df["Close"]).astype(int).values
        # last row's target is NaN -> drop it
        data = data.iloc[:-1].values
        target = target[:-1]

        # Chronological split BEFORE scaling
        split_idx = int(len(data) * 0.8)
        X_train_raw, X_test_raw = data[:split_idx], data[split_idx:]
        y_train, y_test = target[:split_idx], target[split_idx:]

        # Fit scaler on train only
        X_train = self.scaler.fit_transform(X_train_raw)
        X_test = self.scaler.transform(X_test_raw)

        X_train_seq, y_train_seq = self._build_sequences(X_train, y_train)
        X_test_seq, y_test_seq = self._build_sequences(X_test, y_test)

        if len(X_train_seq) == 0:
            raise ValueError(f"Need more data: sequence_length={self.sequence_length}, "
                             f"train size={len(X_train)}")

        # Class weighting via pos_weight in BCEWithLogitsLoss
        pos = max(y_train_seq.sum(), 1)
        neg = max(len(y_train_seq) - pos, 1)
        pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=self.device)

        Xtr = torch.FloatTensor(X_train_seq).to(self.device)
        ytr = torch.FloatTensor(y_train_seq).unsqueeze(1).to(self.device)
        Xte = torch.FloatTensor(X_test_seq).to(self.device)
        yte = torch.FloatTensor(y_test_seq).unsqueeze(1).to(self.device)

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(Xtr, ytr),
            batch_size=batch_size, shuffle=True,
        )

        self.model = LSTMNetwork(input_size=Xtr.shape[2]).to(self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        best_loss = float("inf")
        patience_counter, patience = 0, 12

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            for bx, by in loader:
                optimizer.zero_grad()
                logits = self.model(bx)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()

            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(Xte)
                val_loss = criterion(val_logits, yte).item()
            scheduler.step(val_loss)

            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), self.model_path)
            else:
                patience_counter += 1

            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}  train={epoch_loss/len(loader):.4f}  val={val_loss:.4f}")

            if patience_counter >= patience:
                if verbose:
                    print(f"Early stop at epoch {epoch+1}")
                break

        # Load best weights, evaluate
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        with torch.no_grad():
            test_probs = torch.sigmoid(self.model(Xte)).cpu().numpy().ravel()
        preds = (test_probs >= 0.5).astype(int)
        accuracy = float((preds == y_test_seq).mean()) if len(preds) else 0.0

        joblib.dump(self.scaler, self.scaler_path)
        with open(self.features_path, "w") as fh:
            json.dump(self.feature_columns, fh)
        return {"accuracy": accuracy, "n_train": len(X_train_seq), "n_test": len(X_test_seq)}

    # ---------- inference ----------

    def predict(self, df):
        if not self._ensure_loaded():
            return None
        if any(col not in df.columns for col in self.feature_columns):
            return None

        data = df[self.feature_columns].tail(self.sequence_length)
        if len(data) < self.sequence_length:
            return None

        scaled = self.scaler.transform(data.values)
        x = torch.FloatTensor(scaled).unsqueeze(0).to(self.device)
        with torch.no_grad():
            prob_up = float(torch.sigmoid(self.model(x)).cpu().numpy().ravel()[0])

        prediction = 1 if prob_up >= 0.5 else 0
        return prediction, [1 - prob_up, prob_up]
