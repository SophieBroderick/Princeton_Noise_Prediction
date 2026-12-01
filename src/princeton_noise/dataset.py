"""Convenience access to the processed feature table and the model line-up."""
import json
import numpy as np
import pandas as pd

from . import config as C
from . import models as M
from .features import model_matrix

MODEL_KEYS = ("mean", "traffic", "ridge", "ridge_built")
MODEL_NAMES = {"mean": "Mean baseline",
               "traffic": "Traffic-index (1 feature)",
               "ridge": "Ridge (all features)",
               "ridge_built": "Ridge (built environment only, no traffic)"}


def load_table() -> pd.DataFrame:
    """The feature table written by ``scripts/01_build_features.py``."""
    return pd.read_csv(C.RESULTS_DIR / "features.csv")


def modeling_data():
    """Return ``(table, y, xy, X_all, X_built)``.

    ``X_all`` holds every model feature (47 columns, including two traffic
    features); ``X_built`` drops the traffic features (45 columns).
    """
    d = load_table()
    X = model_matrix(d)
    built = [c for c in X.columns if c not in ("TI", "nearest_aadt_log")]
    return d, d.averageDecibels.values, d[["x", "y"]].values, X, X[built]


def model_specs(d, X, Xb):
    """Mapping ``key -> (callable, input matrix)`` for the four headline models."""
    return {"mean": (M.mean_model, d[["TI"]].values),
            "traffic": (M.traffic_index, d[["TI"]].values),
            "ridge": (M.ridge, X.values),
            "ridge_built": (M.ridge, Xb.values)}


def save_json(obj, path):
    def default(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        return float(o)
    with open(path, "w") as f:
        json.dump(obj, f, default=default, indent=1)


def load_json(name):
    with open(C.RESULTS_DIR / name) as f:
        return json.load(f)
