"""Cross-validation driver and permutation test."""
import numpy as np
import pandas as pd

from . import splits as S
from .metrics import summarize


def run_cv(model, X, y, xy, split_iter, scheme, seed=0):
    """Fit ``model`` on every training set and predict the matching test set.

    Returns a table with one row per (site, split): site index ``i``, the
    prediction ``pred``, the training-mean baseline ``base``, the split id
    ``gid`` and the chosen Ridge penalty ``alpha``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for train, test, gid in split_iter:
        pred, alpha = model(X, y, xy, train, test, scheme, rng)
        rows.append(pd.DataFrame({"i": test, "pred": pred, "base": y[train].mean(),
                                  "gid": [gid] * len(test), "alpha": alpha}))
    return pd.concat(rows, ignore_index=True)


def random_split_skills(model, X, y, xy, reps, seed=1):
    """Skill / RMSE for each of ``reps`` random 80/20 splits (a distribution, not one draw)."""
    out = dict(skill=[], rmse=[], rmse_base=[])
    for train, test, gid in S.random_splits(len(y), reps, seed=seed):
        pred, _ = model(X, y, xy, train, test, "random", np.random.default_rng(gid))
        e, b = y[test] - pred, y[test] - y[train].mean()
        out["skill"].append(float(1 - (e ** 2).sum() / (b ** 2).sum()))
        out["rmse"].append(float(np.sqrt((e ** 2).mean())))
        out["rmse_base"].append(float(np.sqrt((b ** 2).mean())))
    return out


def single_split(model, X, y, xy, seed=42, test_fraction=0.2):
    """One 80/20 split (what a single standard split would report)."""
    n = len(y)
    p = np.random.default_rng(seed).permutation(n)
    k = int(round(n * test_fraction))
    test, train = p[:k], p[k:]
    pred, alpha = model(X, y, xy, train, test, "random", np.random.default_rng(seed))
    e, b = y[test] - pred, y[test] - y[train].mean()
    return dict(skill=float(1 - (e ** 2).sum() / (b ** 2).sum()),
                r2_conventional=float(1 - (e ** 2).sum() / ((y[test] - y[test].mean()) ** 2).sum()),
                rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()), alpha=float(alpha))


def permutation_null(model, X, y, xy, labels, n_perm=200, seed=1000):
    """Skill obtained when the noise labels are shuffled (spatial hold-out).

    Any real predictive signal should beat nearly all of these.
    """
    null = []
    for p in range(n_perm):
        y_perm = np.random.default_rng(seed + p).permutation(y)
        rng = np.random.default_rng(p)
        rows = []
        for train, test, _ in S.leave_one_region_out(xy, labels):
            pred, _ = model(X, y_perm, xy, train, test, "spatial", rng)
            rows.append(pd.DataFrame({"i": test, "pred": pred, "base": y_perm[train].mean()}))
        t = pd.concat(rows)
        yt = y_perm[t.i.values]
        null.append(float(1 - ((yt - t.pred.values) ** 2).sum() / ((yt - t.base.values) ** 2).sum()))
    return null


def spatial_skill_over_layouts(model, X, y, xy, k=8, seeds=15):
    """Mean spatial skill over several different k-means region layouts."""
    vals = []
    for s in range(seeds):
        lab = S.kmeans_regions(xy, k, s)
        vals.append(summarize(run_cv(model, X, y, xy, S.leave_one_region_out(xy, lab), "spatial", seed=s), y)["skill"])
    return float(np.mean(vals))
