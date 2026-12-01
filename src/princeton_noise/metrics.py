"""Skill metrics and uncertainty estimates.

**Skill** is the headline number::

    skill = 1 - SSE(model) / SSE(predict the training-set mean)

0 means "no better than guessing the average level", 1 is perfect, negative is
worse than guessing.  It is an out-of-sample R^2 measured against the same
baseline in every scheme, so random and spatial results are directly comparable.
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def summarize(pred_table: pd.DataFrame, y: np.ndarray) -> dict:
    """Pooled metrics for a table with columns ``i`` (site), ``pred`` and ``base``."""
    t = y[pred_table.i.values]
    err = t - pred_table.pred.values
    base = t - pred_table.base.values
    return dict(skill=float(1 - (err ** 2).sum() / (base ** 2).sum()),
                rmse=float(np.sqrt((err ** 2).mean())), rmse_base=float(np.sqrt((base ** 2).mean())),
                mae=float(np.abs(err).mean()),
                r=float(pearsonr(t, pred_table.pred)[0]), rho=float(spearmanr(t, pred_table.pred)[0]),
                n=int(len(t)))


def region_bootstrap_ci(y, table, n_boot=4000, seed=7, other=None):
    """95% interval for skill by resampling whole regions with replacement.

    Resampling regions (not sites) respects spatial dependence.  With ``other``
    given, returns the interval for how much *better* ``table`` is than ``other``
    (difference in squared error, scaled by the baseline error).
    """
    rng = np.random.default_rng(seed)
    t = table.sort_values("i")
    yt = y[t.i.values]
    se_model = (yt - t.pred.values) ** 2
    se_base = (yt - t.base.values) ** 2
    groups = t.gid.values
    regions = np.unique(groups)
    if other is not None:
        se_other = (yt - other.sort_values("i").pred.values) ** 2
    out = []
    for _ in range(n_boot):
        pick = rng.choice(regions, len(regions), replace=True)
        idx = np.concatenate([np.where(groups == r)[0] for r in pick])
        if other is None:
            out.append(1 - se_model[idx].sum() / se_base[idx].sum())
        else:
            out.append((se_other[idx].sum() - se_model[idx].sum()) / se_base[idx].sum())
    return np.percentile(out, [2.5, 97.5]).tolist()


def within_tolerance(y_true, pred, tol=5.0):
    """Share of sites (percent) predicted within ``tol`` dB of the measurement."""
    return float((np.abs(y_true - pred) <= tol).mean() * 100)
