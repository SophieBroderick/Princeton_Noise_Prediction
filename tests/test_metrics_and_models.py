import numpy as np
import pandas as pd
from princeton_noise import models as M
from princeton_noise import metrics as K
from princeton_noise import evaluation as E
from princeton_noise import splits as S


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 1000, (n, 2))
    X = rng.normal(size=(n, 5))
    y = 50 + 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(0, .5, n)
    return X, y, xy


def test_mean_model_has_zero_skill():
    X, y, xy = _data()
    t = E.run_cv(M.mean_model, X, y, xy, S.random_kfold(len(y), 5, 1), "random")
    assert abs(K.summarize(t, y)["skill"]) < 1e-9


def test_ridge_recovers_a_linear_signal():
    X, y, xy = _data()
    t = E.run_cv(M.ridge, X, y, xy, S.random_kfold(len(y), 5, 1), "random")
    assert K.summarize(t, y)["skill"] > 0.9


def test_traffic_index_model_is_a_line_fit():
    X, y, xy = _data()
    x = X[:, :1]
    y1 = 10 + 2 * x[:, 0]
    pred, _ = M.traffic_index(x, y1, xy, np.arange(100), np.arange(100, 120), "random", None)
    assert np.allclose(pred, y1[100:], atol=1e-8)


def test_perfect_prediction_has_skill_one():
    y = np.arange(10.0)
    t = pd.DataFrame({"i": np.arange(10), "pred": y, "base": y.mean(), "gid": 0})
    assert K.summarize(t, y)["skill"] == 1.0


def test_within_tolerance():
    assert K.within_tolerance(np.array([50., 60.]), np.array([53., 70.]), 5) == 50.0


def test_ridge_path_shrinks_with_penalty():
    X, y, _ = _data()
    Z, _ = M.standardize(X, X)
    lo, hi = M.ridge_path(Z, y, Z, [1e-3, 1e5])
    assert np.var(hi) < np.var(lo)
