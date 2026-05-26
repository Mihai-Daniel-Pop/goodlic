import json
import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

from src.paths import xgb_paths
from src.preprocessor import DataPreprocessor


class XGBoostPredictor:
    """XGBoost classifier with chronological split, scaling, class weighting, walk-forward."""

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = list(DataPreprocessor.BASE_FEATURES)

        paths = xgb_paths("classifier")
        self.model_path = paths["model"]
        self.scaler_path = paths["scaler"]
        self.features_path = paths["features"]

    @staticmethod
    def _scale_pos_weight(y):
        y = np.asarray(y)
        pos = max(int(y.sum()), 1)
        neg = max(len(y) - pos, 1)
        return neg / pos

    def _default_model(self, scale_pos_weight=1.0, **overrides):
        params = dict(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.0,
            reg_lambda=1.0,
            min_child_weight=2,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
        )
        params.update(overrides)
        return xgb.XGBClassifier(**params)

    # ---------- training ----------

    def train(self, X, y, tune=False, n_trials=30, verbose=True):
        if isinstance(X, pd.DataFrame):
            self.feature_columns = list(X.columns)
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)

        split_idx = int(len(X_arr) * 0.8)
        X_train_raw, X_test_raw = X_arr[:split_idx], X_arr[split_idx:]
        y_train, y_test = y_arr[:split_idx], y_arr[split_idx:]

        X_train = self.scaler.fit_transform(X_train_raw)
        X_test = self.scaler.transform(X_test_raw)

        spw = self._scale_pos_weight(y_train)

        if tune:
            best_params = self._tune(X_train, y_train, spw=spw, n_trials=n_trials, verbose=verbose)
            self.model = self._default_model(scale_pos_weight=spw, **best_params)
        else:
            self.model = self._default_model(scale_pos_weight=spw)

        self.model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        preds = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, preds)
        if verbose:
            print(f"XGBoost accuracy: {accuracy:.4f}")
            print(classification_report(y_test, preds, zero_division=0))

        joblib.dump(self.model, self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        with open(self.features_path, "w") as fh:
            json.dump(self.feature_columns, fh)
        return {"accuracy": float(accuracy), "n_train": len(X_train), "n_test": len(X_test)}

    def walk_forward_score(self, X, y, n_splits=5, verbose=True):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        accs = []
        for fold, (tr, te) in enumerate(
            DataPreprocessor.walk_forward_splits(len(X_arr), n_splits=n_splits)
        ):
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X_arr[tr])
            Xte = scaler.transform(X_arr[te])
            spw = self._scale_pos_weight(y_arr[tr])
            model = self._default_model(scale_pos_weight=spw)
            model.fit(Xtr, y_arr[tr], verbose=False)
            acc = accuracy_score(y_arr[te], model.predict(Xte))
            accs.append(acc)
            if verbose:
                print(f"  XGB fold {fold+1}: acc={acc:.4f}  (n_train={len(tr)}, n_test={len(te)})")
        return accs

    def _tune(self, X_train, y_train, spw, n_trials=30, verbose=True):
        try:
            import optuna
        except ImportError:
            if verbose:
                print("optuna not installed — skipping tuning.")
            return {}

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = dict(
                n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
                max_depth=trial.suggest_int("max_depth", 3, 10),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
            )
            model = self._default_model(scale_pos_weight=spw, **params)
            accs = []
            for tr, te in DataPreprocessor.walk_forward_splits(len(X_train), n_splits=3, min_train_frac=0.6):
                model.fit(X_train[tr], y_train[tr], verbose=False)
                accs.append(accuracy_score(y_train[te], model.predict(X_train[te])))
            return float(np.mean(accs))

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        if verbose:
            print(f"  best XGB params: {study.best_params}  (cv acc {study.best_value:.4f})")
        return study.best_params

    # ---------- inference ----------

    def _ensure_loaded(self):
        if self.model is not None:
            return True
        if not os.path.exists(self.model_path):
            return False
        self.model = joblib.load(self.model_path)
        if os.path.exists(self.scaler_path):
            self.scaler = joblib.load(self.scaler_path)
        if os.path.exists(self.features_path):
            with open(self.features_path) as fh:
                self.feature_columns = json.load(fh)
        return True

    def predict(self, current_features):
        if not self._ensure_loaded():
            return None
        if isinstance(current_features, pd.DataFrame):
            current_features = current_features[self.feature_columns].values
        X = self.scaler.transform(np.asarray(current_features))
        pred = int(self.model.predict(X)[0])
        proba = self.model.predict_proba(X)[0]
        return pred, proba

    def get_feature_importance(self):
        if not self._ensure_loaded():
            return None
        return self.model.feature_importances_
