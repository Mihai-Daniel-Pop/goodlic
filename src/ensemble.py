"""Soft-voting ensemble (classification) and averaging ensemble (regression)."""

import numpy as np

from src.lstm_model import LSTMPredictor
from src.model import PredictorAgent
from src.regressors import LSTMRegressor, RFRegressorAgent, XGBoostRegressorPredictor
from src.xgboost_model import XGBoostPredictor


class EnsemblePredictor:
    """
    Combines predictions from already-trained models by averaging their
    class-probability outputs (soft voting). Each model can be assigned
    a custom weight (e.g. weighted by walk-forward CV accuracy).
    """

    def __init__(self, weights=None):
        self.rf = PredictorAgent()
        self.xgb = XGBoostPredictor()
        self.lstm = LSTMPredictor()
        # default uniform weights
        self.weights = weights or {"rf": 1.0, "xgb": 1.0, "lstm": 1.0}

    def set_weights(self, rf_acc, xgb_acc, lstm_acc):
        """Set weights proportional to (accuracy - 0.5), clamped to >= 0.05."""
        def w(a):
            return max(a - 0.5, 0.05)
        self.weights = {"rf": w(rf_acc), "xgb": w(xgb_acc), "lstm": w(lstm_acc)}

    def predict(self, tabular_features, df_for_lstm):
        """
        tabular_features: 2D array shaped (1, n_features) for RF/XGB.
        df_for_lstm: full feature DataFrame for LSTM (needs sequence window).

        Returns dict with per-model results and the ensemble result.
        """
        results = {}

        rf_out = self.rf.predict(tabular_features)
        if rf_out is not None:
            results["rf"] = {"pred": rf_out[0], "proba": np.asarray(rf_out[1], dtype=float)}

        xgb_out = self.xgb.predict(tabular_features)
        if xgb_out is not None:
            results["xgb"] = {"pred": xgb_out[0], "proba": np.asarray(xgb_out[1], dtype=float)}

        lstm_out = self.lstm.predict(df_for_lstm)
        if lstm_out is not None:
            results["lstm"] = {"pred": lstm_out[0], "proba": np.asarray(lstm_out[1], dtype=float)}

        if not results:
            return None

        weighted = np.zeros(2, dtype=float)
        total_w = 0.0
        for name, out in results.items():
            w = self.weights.get(name, 1.0)
            weighted += w * out["proba"]
            total_w += w
        if total_w > 0:
            weighted /= total_w

        ensemble_pred = int(np.argmax(weighted))
        results["ensemble"] = {
            "pred": ensemble_pred,
            "proba": weighted,
            "weights": dict(self.weights),
        }
        return results


class EnsembleRegressor:
    """Averages predicted log-returns from the three regressors."""

    def __init__(self, weights=None):
        self.rf = RFRegressorAgent()
        self.xgb = XGBoostRegressorPredictor()
        self.lstm = LSTMRegressor()
        self.weights = weights or {"rf": 1.0, "xgb": 1.0, "lstm": 1.0}

    def set_weights(self, rf_da, xgb_da, lstm_da):
        """Weight by (directional-accuracy - 0.5), clamped to >= 0.05."""
        def w(a):
            return max(a - 0.5, 0.05)
        self.weights = {"rf": w(rf_da), "xgb": w(xgb_da), "lstm": w(lstm_da)}

    def predict(self, tabular_features, df_for_lstm):
        results = {}

        rf_out = self.rf.predict(tabular_features)
        if rf_out is not None:
            results["rf"] = {"pred_return": float(rf_out)}

        xgb_out = self.xgb.predict(tabular_features)
        if xgb_out is not None:
            results["xgb"] = {"pred_return": float(xgb_out)}

        lstm_out = self.lstm.predict(df_for_lstm)
        if lstm_out is not None:
            results["lstm"] = {"pred_return": float(lstm_out)}

        if not results:
            return None

        total_w, weighted = 0.0, 0.0
        for name, out in results.items():
            w = self.weights.get(name, 1.0)
            weighted += w * out["pred_return"]
            total_w += w
        avg = weighted / total_w if total_w > 0 else 0.0
        results["ensemble"] = {"pred_return": avg, "weights": dict(self.weights)}
        return results
