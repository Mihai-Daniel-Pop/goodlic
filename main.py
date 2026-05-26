"""
CLI entry point: trains all three models on a given ticker and prints
walk-forward CV results. The GUI lives in gui_qt.py.
"""

import argparse
import os

import numpy as np

from src.data_loader import DataLoader
from src.lstm_model import LSTMPredictor
from src.model import PredictorAgent
from src.preprocessor import DataPreprocessor
from src.xgboost_model import XGBoostPredictor


def parse_args():
    p = argparse.ArgumentParser(description="Train stock prediction models.")
    p.add_argument("--ticker", default="NVDA")
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning.")
    p.add_argument("--walk-forward", action="store_true",
                   help="Run walk-forward CV after training.")
    p.add_argument("--skip-lstm", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\n=== Loading {args.ticker} ({args.start} → {args.end}) ===")
    loader = DataLoader(args.ticker, args.start, args.end)
    raw = loader.get_data()
    if raw is None or raw.empty:
        print("No data downloaded.")
        return

    print("\n=== Engineering features ===")
    processor = DataPreprocessor(raw)
    df = processor.add_technical_indicators()
    X, y = processor.prepare_data_for_training()
    print(f"Feature matrix: {X.shape}, target distribution: "
          f"{int(y.sum())} up / {len(y) - int(y.sum())} down")

    print("\n=== Random Forest ===")
    rf = PredictorAgent()
    rf.train(X, y, tune=args.tune)

    print("\n=== XGBoost ===")
    xgbm = XGBoostPredictor()
    xgbm.train(X, y, tune=args.tune)

    if not args.skip_lstm:
        print("\n=== LSTM ===")
        lstm = LSTMPredictor()
        lstm.train(df)

    if args.walk_forward:
        print("\n=== Walk-forward CV ===")
        rf_scores = rf.walk_forward_score(X, y, n_splits=5)
        xgb_scores = xgbm.walk_forward_score(X, y, n_splits=5)
        print(f"\nRF mean acc:  {np.mean(rf_scores):.4f}  std {np.std(rf_scores):.4f}")
        print(f"XGB mean acc: {np.mean(xgb_scores):.4f}  std {np.std(xgb_scores):.4f}")


if __name__ == "__main__":
    main()
