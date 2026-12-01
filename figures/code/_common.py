"""Shared set-up for the figure scripts: import path, results and style."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402
import matplotlib.pyplot as plt        # noqa: E402

from princeton_noise import config as C                       # noqa: E402,F401
from princeton_noise.dataset import load_json, load_table      # noqa: E402,F401
from princeton_noise.plotting import (apply_style, save_figure, draw_basemap, site_extent,  # noqa: E402,F401
                                      PALETTE, MODEL_LABELS)

apply_style()


def evaluation():
    return load_json("evaluation_results.json")


def robustness():
    return load_json("robustness_results.json")


def predictions():
    return pd.read_csv(C.RESULTS_DIR / "primary_predictions.csv")
