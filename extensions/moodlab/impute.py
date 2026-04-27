"""Missing-data handling. Every imputer is fit on TRAIN windows only and works
inside a window (never sees values outside the 21-day history), so there is no
leakage from the future.

    none    keep NaN (only models that accept NaN can use it, e.g. HistGB)
    mean    train-set channel mean
    ffill   carry last value forward inside the window
    linear  linear interpolation inside the window
"""
import numpy as np


class _Base:
    name = "base"

    def fit(self, X):
        self.mu_ = np.nan_to_num(np.nanmean(X, axis=(0, 1)))
        self.sd_ = np.nan_to_num(np.nanstd(X, axis=(0, 1))) + 1e-6
        return self

    def transform(self, X):
        raise NotImplementedError


class NoImpute(_Base):
    name = "none"

    def transform(self, X):
        return X.copy()


class MeanImpute(_Base):
    name = "mean"

    def transform(self, X):
        return np.where(np.isnan(X), self.mu_, X)


class FFillImpute(_Base):
    name = "ffill"

    def transform(self, X):
        out = X.copy()
        out[:, 0, :] = np.where(np.isnan(out[:, 0, :]), self.mu_, out[:, 0, :])
        for t in range(1, out.shape[1]):
            out[:, t, :] = np.where(np.isnan(out[:, t, :]), out[:, t - 1, :], out[:, t, :])
        return out


class LinearImpute(_Base):
    name = "linear"

    def transform(self, X):
        out = X.copy()
        idx = np.arange(X.shape[1])
        for i in range(X.shape[0]):
            for c in range(X.shape[2]):
                v = X[i, :, c]
                m = np.isfinite(v)
                if m.all():
                    continue
                out[i, :, c] = self.mu_[c] if not m.any() else np.interp(idx, idx[m], v[m])
        return out


REGISTRY = {c.name: c for c in (NoImpute, MeanImpute, FFillImpute, LinearImpute)}


def mask_and_score(imputer, X, frac=0.15, seed=0):
    """Hide `frac` of the OBSERVED cells, impute them, return RMSE in
    standardised units (lower = better). Direct test of the imputer itself."""
    rng = np.random.default_rng(seed)
    hide = np.isfinite(X) & (rng.random(X.shape) < frac)
    Xm = X.copy()
    Xm[hide] = np.nan
    Xi = imputer.transform(Xm)
    if np.isnan(Xi[hide]).any():
        return float("nan")          # e.g. NoImpute
    err = (Xi - X)[hide] / np.broadcast_to(imputer.sd_, X.shape)[hide]
    return float(np.sqrt(np.mean(err ** 2)))
