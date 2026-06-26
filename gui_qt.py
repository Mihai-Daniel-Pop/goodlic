

import os
import sys
import traceback
from datetime import date

import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import QDate, QObject, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QIcon, QPalette, QColor
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDateEdit, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSizePolicy, QSpinBox, QSplitter, QStatusBar,
    QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

from src.data_loader import DataLoader, MarketContextLoader
from src.ensemble import EnsemblePredictor, EnsembleRegressor
from src.lstm_model import LSTMPredictor
from src.model import PredictorAgent
from src.preprocessor import DataPreprocessor
from src.regressors import LSTMRegressor, RFRegressorAgent, XGBoostRegressorPredictor
from src.xgboost_model import XGBoostPredictor


# ---------- Theme ----------

LIGHT_QSS = """
* { font-family: 'Segoe UI', 'Helvetica Neue', sans-serif; font-size: 11pt; }

QMainWindow, QWidget { background-color: #f4f5f7; color: #1f2430; }

QGroupBox {
    border: 1px solid #dfe3ea;
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 8px;
    background-color: #ffffff;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #2f6fed;
}

QLineEdit, QDateEdit, QComboBox, QSpinBox, QTextEdit {
    background-color: #ffffff;
    border: 1px solid #d6dae1;
    border-radius: 6px;
    padding: 6px 10px;
    color: #1f2430;
    selection-background-color: #cfe0ff;
    selection-color: #1f2430;
}
QLineEdit:focus, QDateEdit:focus, QComboBox:focus, QSpinBox:focus, QTextEdit:focus {
    border: 1px solid #2f6fed;
}

QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView {
    background-color: #ffffff;
    border: 1px solid #d6dae1;
    selection-background-color: #cfe0ff;
    selection-color: #1f2430;
    color: #1f2430;
}

QPushButton {
    background-color: #ffffff;
    border: 1px solid #d6dae1;
    border-radius: 6px;
    padding: 8px 16px;
    color: #1f2430;
    font-weight: 600;
}
QPushButton:hover { background-color: #eef1f6; }
QPushButton:pressed { background-color: #e2e7ef; }
QPushButton:disabled { background-color: #f0f1f4; color: #a8b0bd; }

QPushButton#primary {
    background-color: #2f6fed;
    color: #ffffff;
    border: 1px solid #2f6fed;
}
QPushButton#primary:hover { background-color: #1f5fe0; }
QPushButton#primary:pressed { background-color: #1a52c8; }

QPushButton#success { background-color: #1f9d57; color: #ffffff; border-color: #1f9d57; }
QPushButton#success:hover { background-color: #18894b; }

QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px; border: 1px solid #c2c8d2; background: #ffffff; }
QCheckBox::indicator:checked { background-color: #2f6fed; border: 1px solid #2f6fed; }

QTabWidget::pane { border: 1px solid #dfe3ea; border-radius: 8px; top: -1px; background: #ffffff; }
QTabBar::tab {
    background: #e9ecf2;
    color: #5a6472;
    padding: 8px 18px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
}
QTabBar::tab:selected { background: #ffffff; color: #2f6fed; border-bottom: 2px solid #2f6fed; }
QTabBar::tab:hover:!selected { background: #f0f2f6; }

QProgressBar {
    border: 1px solid #d6dae1;
    border-radius: 6px;
    background-color: #eef1f6;
    text-align: center;
    color: #1f2430;
}
QProgressBar::chunk { background-color: #2f6fed; border-radius: 5px; }

QStatusBar { background-color: #eceef2; color: #5a6472; border-top: 1px solid #dfe3ea; }

QSplitter::handle { background-color: #dfe3ea; }
QSplitter::handle:hover { background-color: #2f6fed; }

QLabel#cardTitle { color: #5a6472; font-size: 10pt; font-weight: 600; letter-spacing: 1px; }
QLabel#cardValueUp { color: #1f9d57; font-size: 22pt; font-weight: 700; }
QLabel#cardValueDown { color: #d83a4a; font-size: 22pt; font-weight: 700; }
QLabel#cardValueNeutral { color: #1f2430; font-size: 22pt; font-weight: 700; }
QLabel#cardSub { color: #5a6472; font-size: 10pt; }

QLabel#bigHeading { color: #1f2430; font-size: 18pt; font-weight: 700; }
QLabel#subHeading { color: #2f6fed; font-size: 11pt; font-weight: 600; }
"""


def apply_mpl_light():
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#c9ced6",
        "axes.labelcolor": "#1f2430",
        "axes.titlecolor": "#1f2430",
        "xtick.color": "#5a6472",
        "ytick.color": "#5a6472",
        "grid.color": "#e5e8ee",
        "grid.alpha": 0.9,
        "text.color": "#1f2430",
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# ---------- Workers ----------

class AnalysisWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, ticker, start_date, end_date, model_choice,
                 force_retrain, tune, run_walk_forward,
                 mode="Classification", include_market=False):
        super().__init__()
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.model_choice = model_choice
        self.force_retrain = force_retrain
        self.tune = tune
        self.run_walk_forward = run_walk_forward
        self.mode = mode  # "Classification" or "Regression"
        self.include_market = include_market

    def run(self):
        try:
            self.progress.emit(f"Fetching data for {self.ticker}...")
            loader = DataLoader(self.ticker, self.start_date, self.end_date)
            raw_df = loader.get_data()
            if raw_df is None or raw_df.empty:
                self.failed.emit(f"No data found for {self.ticker}")
                return

            processor = DataPreprocessor(raw_df)

            if self.include_market:
                self.progress.emit("Fetching market context (SPY + VIX)...")
                market = MarketContextLoader(self.start_date, self.end_date).get_market_data()
                if market is not None:
                    processor.set_market_context(market)
                else:
                    self.progress.emit("Market data unavailable — continuing without context.")

            self.progress.emit("Engineering features...")
            feature_df = processor.add_technical_indicators()

            if self.mode == "Regression":
                X, y = processor.prepare_data_for_regression()
            else:
                X, y = processor.prepare_data_for_training()

            if len(X) < 100:
                self.failed.emit(f"Not enough data after feature engineering "
                                 f"(got {len(X)} rows). Use a longer date range.")
                return

            results = {
                "ticker": self.ticker,
                "feature_df": feature_df,
                "raw_df": raw_df,
                "X": X, "y": y,
                "mode": self.mode,
                "feature_columns": processor.feature_columns,
                "models": {},
                "walk_forward": {},
            }

            train_each = self.model_choice in ("All", "Ensemble")
            need_rf = train_each or self.model_choice == "Random Forest"
            need_xgb = train_each or self.model_choice == "XGBoost"
            need_lstm = train_each or self.model_choice == "LSTM"

            if self.mode == "Regression":
                self._run_regression(processor, feature_df, X, y, results,
                                     need_rf, need_xgb, need_lstm)
            else:
                self._run_classification(processor, feature_df, X, y, results,
                                         need_rf, need_xgb, need_lstm)

            self.finished.emit(results)

        except Exception:
            self.failed.emit(traceback.format_exc())

    # ---------- classification path ----------

    def _run_classification(self, processor, feature_df, X, y, results,
                            need_rf, need_xgb, need_lstm):
        latest = processor.feature_df[processor.feature_columns].iloc[-1:]

        if need_rf:
            rf = PredictorAgent()
            if self.force_retrain or not os.path.exists(rf.model_path):
                self.progress.emit("Training Random Forest"
                                   + (" (with tuning)" if self.tune else "")
                                   + "...")
                rf.train(X, y, tune=self.tune)
            pred = rf.predict(latest)
            results["models"]["Random Forest"] = {
                "pred": pred[0], "proba": np.asarray(pred[1], dtype=float),
                "importance": rf.feature_importance(),
            }

        if need_xgb:
            xgbm = XGBoostPredictor()
            if self.force_retrain or not os.path.exists(xgbm.model_path):
                self.progress.emit("Training XGBoost"
                                   + (" (with tuning)" if self.tune else "")
                                   + "...")
                xgbm.train(X, y, tune=self.tune)
            pred = xgbm.predict(latest)
            results["models"]["XGBoost"] = {
                "pred": pred[0], "proba": np.asarray(pred[1], dtype=float),
                "importance": xgbm.get_feature_importance(),
            }

        if need_lstm:
            lstm = LSTMPredictor()
            if self.force_retrain or not os.path.exists(lstm.model_path):
                self.progress.emit("Training LSTM (this can take a minute)...")
                lstm.train(feature_df)
            pred = lstm.predict(feature_df)
            if pred is not None:
                results["models"]["LSTM"] = {
                    "pred": pred[0], "proba": np.asarray(pred[1], dtype=float),
                    "importance": None,
                }

        if self.model_choice in ("All", "Ensemble") and len(results["models"]) > 0:
            self.progress.emit("Running ensemble...")
            ens = EnsemblePredictor()
            ens_out = ens.predict(latest, feature_df)
            if ens_out is not None and "ensemble" in ens_out:
                results["models"]["Ensemble"] = {
                    "pred": ens_out["ensemble"]["pred"],
                    "proba": ens_out["ensemble"]["proba"],
                    "importance": None,
                }

        if self.run_walk_forward:
            self.progress.emit("Walk-forward CV (RF)...")
            results["walk_forward"]["Random Forest"] = \
                PredictorAgent().walk_forward_score(X, y, n_splits=5, verbose=False)
            self.progress.emit("Walk-forward CV (XGBoost)...")
            results["walk_forward"]["XGBoost"] = \
                XGBoostPredictor().walk_forward_score(X, y, n_splits=5, verbose=False)

    # ---------- regression path ----------

    def _run_regression(self, processor, feature_df, X, y, results,
                        need_rf, need_xgb, need_lstm):
        latest = processor.feature_df[processor.feature_columns].iloc[-1:]

        if need_rf:
            rf = RFRegressorAgent()
            if self.force_retrain or not os.path.exists(rf.model_path):
                self.progress.emit("Training RF regressor...")
                rf.train(X, y)
            pred = rf.predict(latest)
            results["models"]["Random Forest"] = {
                "pred_return": pred, "importance": None,
            }

        if need_xgb:
            xgbm = XGBoostRegressorPredictor()
            if self.force_retrain or not os.path.exists(xgbm.model_path):
                self.progress.emit("Training XGB regressor...")
                xgbm.train(X, y)
            pred = xgbm.predict(latest)
            results["models"]["XGBoost"] = {
                "pred_return": pred,
                "importance": xgbm.get_feature_importance(),
            }

        if need_lstm:
            lstm = LSTMRegressor()
            if self.force_retrain or not os.path.exists(lstm.model_path):
                self.progress.emit("Training LSTM regressor...")
                lstm.train(feature_df)
            pred = lstm.predict(feature_df)
            if pred is not None:
                results["models"]["LSTM"] = {
                    "pred_return": pred, "importance": None,
                }

        if self.model_choice in ("All", "Ensemble") and len(results["models"]) > 0:
            self.progress.emit("Running regression ensemble...")
            ens = EnsembleRegressor()
            ens_out = ens.predict(latest, feature_df)
            if ens_out is not None and "ensemble" in ens_out:
                results["models"]["Ensemble"] = {
                    "pred_return": ens_out["ensemble"]["pred_return"],
                    "importance": None,
                }

        if self.run_walk_forward:
            self.progress.emit("Walk-forward CV (RF regressor)...")
            results["walk_forward"]["Random Forest"] = \
                RFRegressorAgent().walk_forward_score(X, y, n_splits=5, verbose=False)
            self.progress.emit("Walk-forward CV (XGB regressor)...")
            results["walk_forward"]["XGBoost"] = \
                XGBoostRegressorPredictor().walk_forward_score(X, y, n_splits=5, verbose=False)


# ---------- UI components ----------

class PredictionCard(QFrame):
    """A single colored card showing one model's prediction."""

    def __init__(self, name):
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "QFrame { background-color: #ffffff; border: 1px solid #e2e6ed;"
            " border-radius: 10px; padding: 10px; }"
        )
        self.setMinimumWidth(180)

        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.setContentsMargins(14, 14, 14, 14)

        self.title_lbl = QLabel(name.upper())
        self.title_lbl.setObjectName("cardTitle")

        self.value_lbl = QLabel("—")
        self.value_lbl.setObjectName("cardValueNeutral")

        self.conf_lbl = QLabel("confidence —")
        self.conf_lbl.setObjectName("cardSub")

        layout.addWidget(self.title_lbl)
        layout.addWidget(self.value_lbl)
        layout.addWidget(self.conf_lbl)
        layout.addStretch()

    def update_result(self, pred, proba):
        if pred == 1:
            self.value_lbl.setText("UP ▲")
            self.value_lbl.setObjectName("cardValueUp")
        else:
            self.value_lbl.setText("DOWN ▼")
            self.value_lbl.setObjectName("cardValueDown")
        self.value_lbl.style().unpolish(self.value_lbl)
        self.value_lbl.style().polish(self.value_lbl)
        conf = float(proba[pred]) * 100
        self.conf_lbl.setText(f"confidence {conf:.2f}%")

    def update_return(self, log_return):
        pct = (np.exp(log_return) - 1) * 100
        sign = "▲" if pct >= 0 else "▼"
        self.value_lbl.setText(f"{pct:+.2f}% {sign}")
        self.value_lbl.setObjectName("cardValueUp" if pct >= 0 else "cardValueDown")
        self.value_lbl.style().unpolish(self.value_lbl)
        self.value_lbl.style().polish(self.value_lbl)
        self.conf_lbl.setText(f"log-return {log_return:+.5f}")

    def reset(self):
        self.value_lbl.setText("—")
        self.value_lbl.setObjectName("cardValueNeutral")
        self.value_lbl.style().unpolish(self.value_lbl)
        self.value_lbl.style().polish(self.value_lbl)
        self.conf_lbl.setText("—")


class MplWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(facecolor="#ffffff")
        self.canvas = FigureCanvas(self.figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)


# ---------- Main window ----------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Stock Prediction System")
        self.resize(1400, 900)

        self.worker = None
        self.thread = None
        self.last_results = None

        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)

        # ---- Sidebar ----
        sidebar = QWidget()
        sidebar.setFixedWidth(320)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setSpacing(12)

        title = QLabel("📈  Stock Predictor")
        title.setObjectName("bigHeading")
        sub = QLabel("Multi-model thesis prototype")
        sub.setObjectName("subHeading")
        sb_layout.addWidget(title)
        sb_layout.addWidget(sub)

        cfg_box = QGroupBox("Configuration")
        cfg_layout = QGridLayout(cfg_box)
        cfg_layout.setVerticalSpacing(10)

        cfg_layout.addWidget(QLabel("Ticker:"), 0, 0)
        self.ticker_input = QLineEdit("NVDA")
        cfg_layout.addWidget(self.ticker_input, 0, 1)

        cfg_layout.addWidget(QLabel("Start:"), 1, 0)
        self.start_date = QDateEdit(QDate(2023, 1, 1))
        self.start_date.setCalendarPopup(True)
        self.start_date.setDisplayFormat("yyyy-MM-dd")
        cfg_layout.addWidget(self.start_date, 1, 1)

        cfg_layout.addWidget(QLabel("End:"), 2, 0)
        today = date.today()
        self.end_date = QDateEdit(QDate(today.year, today.month, today.day))
        self.end_date.setCalendarPopup(True)
        self.end_date.setDisplayFormat("yyyy-MM-dd")
        cfg_layout.addWidget(self.end_date, 2, 1)

        cfg_layout.addWidget(QLabel("Model:"), 3, 0)
        self.model_combo = QComboBox()
        self.model_combo.addItems(["All", "Ensemble", "Random Forest", "XGBoost", "LSTM"])
        cfg_layout.addWidget(self.model_combo, 3, 1)

        cfg_layout.addWidget(QLabel("Mode:"), 4, 0)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Classification", "Regression"])
        self.mode_combo.setToolTip(
            "Classification: predict up/down direction.\n"
            "Regression: predict next-day log-return magnitude."
        )
        cfg_layout.addWidget(self.mode_combo, 4, 1)

        sb_layout.addWidget(cfg_box)

        opts_box = QGroupBox("Options")
        opts_layout = QVBoxLayout(opts_box)
        self.market_cb = QCheckBox("Include market context (SPY + VIX)")
        self.market_cb.setChecked(True)
        self.market_cb.setToolTip("Adds SPY return, VIX level/change, beta, "
                                  "relative strength, excess return.")
        self.force_retrain_cb = QCheckBox("Force retrain")
        self.tune_cb = QCheckBox("Hyperparameter tuning (Optuna)")
        self.tune_cb.setToolTip("Slower. Tunes RF and XGBoost via walk-forward CV.")
        self.walkforward_cb = QCheckBox("Run walk-forward CV after analysis")
        opts_layout.addWidget(self.market_cb)
        opts_layout.addWidget(self.force_retrain_cb)
        opts_layout.addWidget(self.tune_cb)
        opts_layout.addWidget(self.walkforward_cb)
        sb_layout.addWidget(opts_box)

        self.run_btn = QPushButton("Run Analysis")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self._on_run)
        sb_layout.addWidget(self.run_btn)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        sb_layout.addWidget(self.progress)

        sb_layout.addStretch()

        legend = QLabel(
            "<small style='color:#5a6472'>"
            "<b>Tips</b><br>"
            "• Use 1y+ of data for stable training.<br>"
            "• 'Ensemble' soft-votes all three models.<br>"
            "• Tuning is slow but improves accuracy.<br>"
            "• First run trains all models from scratch."
            "</small>"
        )
        legend.setWordWrap(True)
        sb_layout.addWidget(legend)

        root.addWidget(sidebar)

        # ---- Main content (tabs) ----
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_prediction_tab(), "🎯 Prediction")
        self.tabs.addTab(self._build_chart_tab(), "📊 Price Chart")
        self.tabs.addTab(self._build_walkforward_tab(), "🔄 Walk-Forward")
        self.tabs.addTab(self._build_importance_tab(), "🧠 Feature Importance")
        self.tabs.addTab(self._build_log_tab(), "📜 Log")
        root.addWidget(self.tabs, stretch=1)

        # ---- Status bar ----
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready.")

    def _build_prediction_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(14)

        header = QLabel("Latest Prediction (next trading day)")
        header.setObjectName("bigHeading")
        layout.addWidget(header)

        self.cards_row = QHBoxLayout()
        self.cards_row.setSpacing(12)
        self.cards = {}
        for name in ["Random Forest", "XGBoost", "LSTM", "Ensemble"]:
            card = PredictionCard(name)
            self.cards[name] = card
            self.cards_row.addWidget(card)
        layout.addLayout(self.cards_row)

        # Probability / return chart (title updates per mode)
        self.proba_widget = MplWidget()
        self.proba_box = QGroupBox("Per-model probabilities")
        proba_layout = QVBoxLayout(self.proba_box)
        proba_layout.addWidget(self.proba_widget)
        layout.addWidget(self.proba_box, stretch=1)

        return w

    def _build_chart_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        self.price_widget = MplWidget()
        layout.addWidget(self.price_widget)
        return w

    def _build_walkforward_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        info = QLabel(
            "Walk-forward CV trains on an expanding window and tests on the next chunk. "
            "Enable in the sidebar and click Run Analysis."
        )
        info.setObjectName("subHeading")
        info.setWordWrap(True)
        layout.addWidget(info)
        self.wf_widget = MplWidget()
        layout.addWidget(self.wf_widget, stretch=1)
        return w

    def _build_importance_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        self.fi_widget = MplWidget()
        layout.addWidget(self.fi_widget)
        return w

    def _build_log_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet(
            "QTextEdit { font-family: 'Cascadia Code', 'Consolas', monospace; font-size: 10pt; }"
        )
        layout.addWidget(self.log_text)
        return w

    # ---------- Run analysis ----------

    def _log(self, msg):
        self.log_text.append(msg)
        self.status.showMessage(msg)

    def _on_run(self):
        ticker = self.ticker_input.text().strip().upper()
        if not ticker:
            QMessageBox.warning(self, "Missing ticker", "Please enter a stock ticker.")
            return

        start = self.start_date.date().toString("yyyy-MM-dd")
        end = self.end_date.date().toString("yyyy-MM-dd")

        self.run_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.log_text.clear()
        for card in self.cards.values():
            card.reset()

        self.worker = AnalysisWorker(
            ticker=ticker,
            start_date=start,
            end_date=end,
            model_choice=self.model_combo.currentText(),
            force_retrain=self.force_retrain_cb.isChecked(),
            tune=self.tune_cb.isChecked(),
            run_walk_forward=self.walkforward_cb.isChecked(),
            mode=self.mode_combo.currentText(),
            include_market=self.market_cb.isChecked(),
        )
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._log)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def _on_finished(self, results):
        self.last_results = results
        mode = results.get("mode", "Classification")
        n_feats = len(results.get("feature_columns", []))
        self._log(f"Analysis complete. mode={mode}  features={n_feats}")
        self.progress.setVisible(False)
        self.run_btn.setEnabled(True)

        # Update cards
        for name, card in self.cards.items():
            if name in results["models"]:
                m = results["models"][name]
                if mode == "Regression":
                    card.update_return(m["pred_return"])
                else:
                    card.update_result(m["pred"], m["proba"])

        if mode == "Regression":
            self.proba_box.setTitle("Per-model predicted returns")
            self._plot_returns(results)
        else:
            self.proba_box.setTitle("Per-model probabilities")
            self._plot_probabilities(results)

        self._plot_price_chart(results["ticker"], results["feature_df"])
        if results["walk_forward"]:
            self._plot_walk_forward(results["walk_forward"], mode)
        self._plot_feature_importance(results["models"], results.get("feature_columns"))

    def _on_failed(self, err_msg):
        self.progress.setVisible(False)
        self.run_btn.setEnabled(True)
        self._log(f"ERROR:\n{err_msg}")
        QMessageBox.critical(self, "Analysis failed", err_msg.splitlines()[-1])

    # ---------- Plots ----------

    def _plot_probabilities(self, results):
        fig = self.proba_widget.figure
        fig.clear()
        ax = fig.add_subplot(111)

        names = list(results["models"].keys())
        if not names:
            self.proba_widget.canvas.draw()
            return

        up_probs = [results["models"][n]["proba"][1] * 100 for n in names]
        colors = ["#1f9d57" if p >= 50 else "#d83a4a" for p in up_probs]

        bars = ax.barh(names, up_probs, color=colors, edgecolor="#ffffff")
        ax.axvline(50, color="#2f6fed", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_xlim(0, 100)
        ax.set_xlabel("P(UP) %")
        ax.set_title("Probability of upward move — per model")

        for bar, p in zip(bars, up_probs):
            ax.text(min(p + 2, 96), bar.get_y() + bar.get_height() / 2,
                    f"{p:.1f}%", va="center", color="#1f2430", fontweight="bold")

        fig.tight_layout()
        self.proba_widget.canvas.draw()

    def _plot_returns(self, results):
        fig = self.proba_widget.figure
        fig.clear()
        ax = fig.add_subplot(111)

        names = list(results["models"].keys())
        if not names:
            self.proba_widget.canvas.draw()
            return

        pcts = [(np.exp(results["models"][n]["pred_return"]) - 1) * 100 for n in names]
        colors = ["#1f9d57" if p >= 0 else "#d83a4a" for p in pcts]
        bars = ax.barh(names, pcts, color=colors, edgecolor="#ffffff")
        ax.axvline(0, color="#2f6fed", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_xlabel("Predicted next-day return (%)")
        ax.set_title("Predicted next-day return — per model")

        for bar, p in zip(bars, pcts):
            offset = 0.05 if p >= 0 else -0.05
            ha = "left" if p >= 0 else "right"
            ax.text(p + offset, bar.get_y() + bar.get_height() / 2,
                    f"{p:+.2f}%", va="center", ha=ha,
                    color="#1f2430", fontweight="bold")

        fig.tight_layout()
        self.proba_widget.canvas.draw()

    def _plot_price_chart(self, ticker, df):
        fig = self.price_widget.figure
        fig.clear()
        ax = fig.add_subplot(111)

        ax.plot(df.index, df["Close"], color="#2f6fed", linewidth=1.5, label="Close")

        if "Close" in df.columns:
            sma20 = df["Close"].rolling(20).mean()
            sma50 = df["Close"].rolling(50).mean()
            ax.plot(df.index, sma20, color="#d9820a", linewidth=1, alpha=0.9, label="SMA 20")
            ax.plot(df.index, sma50, color="#7c5cdc", linewidth=1, alpha=0.9, label="SMA 50")

        ax.set_title(f"{ticker}  —  Price & moving averages")
        ax.set_ylabel("Price")
        ax.legend(loc="upper left", facecolor="#ffffff", edgecolor="#d6dae1")
        fig.autofmt_xdate()
        fig.tight_layout()
        self.price_widget.canvas.draw()

    def _plot_walk_forward(self, wf, mode="Classification"):
        fig = self.wf_widget.figure
        fig.clear()
        ax = fig.add_subplot(111)

        models = list(wf.keys())
        n_folds = max(len(v) for v in wf.values())
        x = np.arange(n_folds)
        width = 0.35

        colors = {"Random Forest": "#1f9d57", "XGBoost": "#2f6fed", "LSTM": "#7c5cdc"}
        for i, name in enumerate(models):
            scores = wf[name]
            ax.bar(x + (i - len(models) / 2 + 0.5) * width, scores, width,
                   label=f"{name} (mean {np.mean(scores):.3f})",
                   color=colors.get(name, "#8a93a3"), edgecolor="#ffffff")

        ax.axhline(0.5, color="#d83a4a", linestyle="--", linewidth=1, label="Random baseline")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Fold {i+1}" for i in range(n_folds)])
        ax.set_ylabel("Directional accuracy" if mode == "Regression" else "Accuracy")
        ax.set_ylim(0, 1)
        title = ("Walk-forward CV — directional accuracy (regression)"
                 if mode == "Regression" else "Walk-forward cross-validation")
        ax.set_title(title)
        ax.legend(loc="lower right", facecolor="#ffffff", edgecolor="#d6dae1")
        fig.tight_layout()
        self.wf_widget.canvas.draw()

    def _plot_feature_importance(self, models, feature_names=None):
        fig = self.fi_widget.figure
        fig.clear()
        if not feature_names:
            feature_names = DataPreprocessor.BASE_FEATURES

        has_data = any(m.get("importance") is not None for m in models.values())
        if not has_data:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No feature importances available.\n"
                    "Train Random Forest or XGBoost first.",
                    ha="center", va="center", color="#5a6472")
            ax.set_axis_off()
            self.fi_widget.canvas.draw()
            return

        n_panels = sum(1 for m in models.values() if m.get("importance") is not None)
        idx = 1
        for name, m in models.items():
            imp = m.get("importance")
            if imp is None:
                continue
            ax = fig.add_subplot(1, n_panels, idx)
            order = np.argsort(imp)[::-1]
            top = order[:12]
            ax.barh(
                [feature_names[i] for i in top][::-1],
                [imp[i] for i in top][::-1],
                color="#2f6fed", edgecolor="#ffffff",
            )
            ax.set_title(f"{name} — top 12")
            idx += 1
        fig.tight_layout()
        self.fi_widget.canvas.draw()


def main():
    apply_mpl_light()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # extra palette so native dialogs match
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#f4f5f7"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#1f2430"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#f4f5f7"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#1f2430"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#1f2430"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#1f2430"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#2f6fed"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)

    app.setStyleSheet(LIGHT_QSS)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
