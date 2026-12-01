"""Train/test splitting schemes.

Every generator yields ``(train_idx, test_idx, group_id)`` tuples so that the
evaluation code is identical for all schemes.

*Random* schemes ignore geography.  Because neighbouring sites share
surroundings and noise, a random test site nearly always has a training site a
few metres away, which makes models look better than they are in new places.

*Spatial* schemes divide the study area into regions and hold out one whole
region at a time, so the model is always tested on ground it has not seen.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


# ------------------------------------------------------------------ random
def random_splits(n, reps, seed=0, test_fraction=0.2):
    """``reps`` independent random train/test splits (default 80/20)."""
    rng = np.random.default_rng(seed)
    k = int(round(n * test_fraction))
    for r in range(reps):
        p = rng.permutation(n)
        yield p[k:], p[:k], r


def random_kfold(n, k, reps, seed=0):
    """``reps`` repeats of random k-fold cross-validation."""
    rng = np.random.default_rng(seed)
    for r in range(reps):
        p = rng.permutation(n)
        for i, fold in enumerate(np.array_split(p, k)):
            yield np.setdiff1d(p, fold), fold, (r, i)


# ------------------------------------------------------------------ spatial
def kmeans_regions(xy, k, seed):
    """Label each site with one of ``k`` compact geographic regions (k-means on x, y)."""
    return KMeans(k, n_init=10, random_state=seed).fit(xy).labels_


def grid_regions(xy, size, rng):
    """Label sites by the ``size``-metre square grid cell they fall in (random offset)."""
    off = rng.uniform(0, size, 2)
    ix = np.floor((xy[:, 0] - off[0]) / size).astype(int)
    iy = np.floor((xy[:, 1] - off[1]) / size).astype(int)
    return pd.factorize(ix * 1000 + iy)[0]


def leave_one_region_out(xy, labels, buffer=0.0):
    """Hold out each region in turn.

    ``buffer`` (metres) additionally removes training sites closer than that to
    the held-out region, which stops information leaking across the border.
    """
    for r in np.unique(labels):
        test = np.where(labels == r)[0]
        train = np.where(labels != r)[0]
        if buffer > 0:
            d = np.sqrt(((xy[train][:, None, :] - xy[test][None, :, :]) ** 2).sum(2)).min(1)
            train = train[d > buffer]
        yield train, test, r


def inner_folds(n, xy, scheme, rng, k=5):
    """Folds used *inside* a training set to choose the Ridge penalty.

    The inner scheme mirrors the outer one (random folds for random splits,
    geographic folds for spatial splits) so tuning never sees the test region.
    """
    if scheme == "random":
        return np.array_split(rng.permutation(n), k)
    labels = KMeans(k, n_init=3, random_state=int(rng.integers(1e9))).fit(xy).labels_
    return [np.where(labels == i)[0] for i in range(k)]
