"""Forecasters. All take windows X (N, L, C) in RAW units (already imputed,
except HistGB which accepts NaN) and return one predicted number per window:
the mean mood over the next H days.

    naive      mean of the last 7 days of mood (the number to beat)
    ridge      ridge regression on summary features
    hgb        gradient boosting on summary features (accepts NaN natively)
"""
import warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import MOOD_IDX


def featurize(X):
    """Per channel: mean of last 7d, mean of previous 7d, their difference,
    std of last 7d, and the last value."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        last = np.nanmean(X[:, -7:, :], axis=1)
        prev = np.nanmean(X[:, -14:-7, :], axis=1)
        sd = np.nanstd(X[:, -7:, :], axis=1)
    return np.concatenate([last, prev, last - prev, sd, X[:, -1, :]], axis=1)


class Naive:
    name = "naive"
    accepts_nan = True

    def fit(self, X, y):
        self.fallback_ = float(np.mean(y))
        return self

    def predict(self, X):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = np.nanmean(X[:, -7:, MOOD_IDX], axis=1)
        return np.where(np.isfinite(p), p, self.fallback_)


class Ridge:
    name = "ridge"
    accepts_nan = False

    def fit(self, X, y):
        self.m_ = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))
        self.m_.fit(featurize(X), y)
        return self

    def predict(self, X):
        return self.m_.predict(featurize(X))


class HGB:
    name = "hgb"
    accepts_nan = True

    def fit(self, X, y):
        self.m_ = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05,
                                                max_iter=200, l2_regularization=1.0,
                                                random_state=0)
        self.m_.fit(featurize(X), y)
        return self

    def predict(self, X):
        return self.m_.predict(featurize(X))


REGISTRY = {c.name: c for c in (Naive, Ridge, HGB)}
