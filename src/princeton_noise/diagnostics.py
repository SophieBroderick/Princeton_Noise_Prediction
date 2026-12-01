"""Diagnostics that explain *why* results look the way they do."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

VARIOGRAM_BINS_M = [0, 5, 10, 15, 20, 30, 50, 75, 100, 150, 250, 400, 600, 1000, 1500, 2500]


def semivariogram(xy, values, bins=VARIOGRAM_BINS_M):
    """Half the mean squared difference between pairs of sites, by separation distance.

    The value at very short range estimates the noise floor: how much two
    almost-identical places still differ.  That floor limits any model's R^2.
    """
    n = len(values)
    iu = np.triu_indices(n, 1)
    dist = pdist(xy)
    sq = 0.5 * (values[:, None] - values[None, :])[iu] ** 2
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (dist > lo) & (dist <= hi)
        rows.append((lo, hi, int(m.sum()), float(sq[m].mean()) if m.any() else np.nan))
    return pd.DataFrame(rows, columns=["lo_m", "hi_m", "pairs", "semivariance"])


def walks(xy, gap_m=150.0):
    """Group consecutive sites into continuous walks (a jump > ``gap_m`` starts a new walk)."""
    step = np.r_[0.0, np.sqrt((np.diff(xy, axis=0) ** 2).sum(1))]
    return np.cumsum(step > gap_m)


def session_effects(xy, residuals):
    """How much of the leftover error is shared within a walk (time-of-day / session effects)."""
    w = walks(xy)
    sizes = pd.Series(w).value_counts()
    big = sizes[sizes >= 5].index
    m = np.isin(w, big)
    group_mean = pd.Series(residuals[m]).groupby(w[m]).transform("mean")
    return dict(n_walks=int(w.max() + 1),
                lag1_autocorrelation=float(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]),
                between_walk_variance_share=float(group_mean.var() / pd.Series(residuals[m]).var()))


def ridge_coefficients(Z, y, alpha):
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return Vt.T @ ((s / (s ** 2 + alpha)) * (U.T @ (y - y.mean())))


def coefficient_stability(X, y, alpha, n_boot=500, seed=5):
    """Standardised Ridge coefficients with 90% bootstrap intervals."""
    rng = np.random.default_rng(seed)
    Z = (X - X.mean(0)) / X.std(0)
    c0 = ridge_coefficients(Z, y, alpha)
    boots = np.array([ridge_coefficients(Z[i], y[i], alpha)
                      for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))])
    return c0, np.percentile(boots, 5, axis=0), np.percentile(boots, 95, axis=0)
