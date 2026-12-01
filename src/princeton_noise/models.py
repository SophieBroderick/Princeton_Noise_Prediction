"""Prediction models.

All models share one signature so the evaluation code can treat them alike::

    model(X, y, xy, train_idx, test_idx, scheme, rng) -> (predictions, penalty)

``scheme`` is ``"random"`` or ``"spatial"`` and only affects how the Ridge
penalty is tuned (see :func:`splits.inner_folds`).

Models
------
mean_model        Predict the training mean (the baseline every model must beat).
traffic_index     One-feature straight-line fit on the Traffic Index.
make_ridge(...)   Ridge regression with the penalty chosen by nested
                  cross-validation; optional safeguards used in robustness tests.
random_forest     Nonlinear reference model.
"""
import numpy as np

from .splits import inner_folds

ALPHAS = np.logspace(-2, 3.5, 28)           # penalty grid for the standard Ridge
WIDE_ALPHAS = np.logspace(-2, 6, 36)        # allows the Ridge to shrink toward a fixed baseline


def standardize(train, test):
    """Z-score both arrays using the *training* mean and spread only."""
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return (train - mu) / sd, (test - mu) / sd


def ridge_path(Z_train, y_train, Z_test, alphas):
    """Ridge predictions for every penalty in ``alphas`` using one SVD (fast)."""
    y_mean = y_train.mean()
    U, s, Vt = np.linalg.svd(Z_train, full_matrices=False)
    Uty = U.T @ (y_train - y_mean)
    return np.array([Z_test @ (Vt.T @ ((s / (s ** 2 + a)) * Uty)) + y_mean for a in alphas])


def mean_model(X, y, xy, train, test, scheme, rng):
    return np.full(len(test), y[train].mean()), 0.0


def traffic_index(X, y, xy, train, test, scheme, rng):
    """y = a + b * TI, fitted by ordinary least squares on the training sites."""
    A = np.c_[np.ones(len(train)), X[train, 0]]
    a, b = np.linalg.lstsq(A, y[train], rcond=None)[0]
    return a + b * X[test, 0], 0.0


def make_ridge(winsorize=False, clip_predictions=False, unpenalized_col=None,
               alphas=ALPHAS, two_stage_col=None):
    """Build a Ridge model.

    Parameters
    ----------
    winsorize : clip each feature to the training 2.5-97.5 percentile range
    clip_predictions : clip predictions to the range of training noise levels
    unpenalized_col : column index left (almost) unpenalised
    two_stage_col : column index of a feature to fit by a straight line first;
        Ridge then models the residual (falls back to the line if features add nothing)
    """
    def model(X, y, xy, train, test, scheme, rng):
        Xtr, Xte, ytr = X[train].copy(), X[test].copy(), y[train]
        if winsorize:
            lo, hi = np.percentile(Xtr, [2.5, 97.5], axis=0)
            Xtr, Xte = np.clip(Xtr, lo, hi), np.clip(Xte, lo, hi)
        if two_stage_col is not None:
            a, b = np.linalg.lstsq(np.c_[np.ones(len(train)), X[train][:, two_stage_col]], ytr, rcond=None)[0]
            base_tr, base_te = a + b * X[train][:, two_stage_col], a + b * X[test][:, two_stage_col]
            target = ytr - base_tr
        else:
            base_te, target = 0.0, ytr

        def scale(Z):
            Z = Z.copy()
            if unpenalized_col is not None:
                Z[:, unpenalized_col] *= 30
            return Z

        # choose the penalty by inner cross-validation inside the training set
        mse = np.zeros(len(alphas))
        for fold in inner_folds(len(train), xy[train], scheme, rng):
            keep = np.ones(len(train), bool)
            keep[fold] = False
            Za, Zb = standardize(Xtr[keep], Xtr[fold])
            P = ridge_path(scale(Za), target[keep], scale(Zb), alphas)
            mse += ((P - target[fold][None, :]) ** 2).sum(1)
        alpha = alphas[np.argmin(mse)]

        Ztr, Zte = standardize(Xtr, Xte)
        pred = ridge_path(scale(Ztr), target, scale(Zte), [alpha])[0] + base_te
        if clip_predictions:
            pred = np.clip(pred, ytr.min(), ytr.max())
        return pred, alpha
    return model


ridge = make_ridge()


def random_forest(X, y, xy, train, test, scheme, rng):
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(200, min_samples_leaf=3, max_features=0.33, random_state=0, n_jobs=-1)
    return rf.fit(X[train], y[train]).predict(X[test]), 0.0
