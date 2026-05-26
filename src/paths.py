"""
Central place for filesystem paths. Each model class asks here for its
model/scaler/features triplet, so layout changes only need to happen here.
"""

import os

_THIS = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(_THIS)
MODELS_DIR = os.path.join(ROOT_DIR, "models")
DATA_DIR = os.path.join(ROOT_DIR, "data")


def _ensure(path):
    os.makedirs(path, exist_ok=True)
    return path


def _bundle(folder, task, model_ext):
    base = _ensure(os.path.join(MODELS_DIR, folder))
    return {
        "model": os.path.join(base, f"{task}.{model_ext}"),
        "scaler": os.path.join(base, f"{task}_scaler.pkl"),
        "features": os.path.join(base, f"{task}_features.json"),
    }


def rf_paths(task="classifier"):
    """task is 'classifier' or 'regressor'."""
    return _bundle("rf", task, "pkl")


def xgb_paths(task="classifier"):
    return _bundle("xgb", task, "pkl")


def lstm_paths(task="classifier"):
    return _bundle("lstm", task, "pth")
