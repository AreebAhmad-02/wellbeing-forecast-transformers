"""Forecasters. All take windows X (N, L, C) in RAW units (already imputed,
except HistGB which accepts NaN) and return one predicted number per window:
the mean mood over the next H days.

    naive      mean of the last 7 days of mood (the number to beat)
    ridge      ridge regression on summary features
    hgb        gradient boosting on summary features (accepts NaN natively)
    patchtst   small PatchTST-style transformer, trained on your data
    chronos    pretrained Chronos-Bolt, zero-shot, on the mood channel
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


class PatchTST:
    """Channel-independent patch transformer (after Nie et al., 2023, 'A Time
    Series is Worth 64 Words'). Each channel's 21-day history is cut into
    overlapping 3-day patches; a shared transformer encodes each channel; the
    concatenated encodings feed a linear head. Small on purpose: with ~20
    people a large model just memorises them."""
    name = "patchtst"
    accepts_nan = False

    def __init__(self, patch_len=3, stride=1, d_model=32, n_heads=4, n_layers=2,
                 dropout=0.2, epochs=60, lr=1e-3, wd=1e-2, batch=64, seed=0):
        self.kw = dict(patch_len=patch_len, stride=stride, d_model=d_model,
                       n_heads=n_heads, n_layers=n_layers, dropout=dropout)
        self.epochs, self.lr, self.wd, self.batch, self.seed = epochs, lr, wd, batch, seed

    def _net(self, L, C):
        import torch
        import torch.nn as nn
        kw = self.kw

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.pl, s.st = kw["patch_len"], kw["stride"]
                P = (L - s.pl) // s.st + 1
                D = kw["d_model"]
                s.embed = nn.Linear(s.pl, D)
                s.pos = nn.Parameter(torch.zeros(1, P, D))
                layer = nn.TransformerEncoderLayer(D, kw["n_heads"], dim_feedforward=2 * D,
                                                   dropout=kw["dropout"], batch_first=True)
                s.enc = nn.TransformerEncoder(layer, kw["n_layers"])
                s.head = nn.Sequential(nn.Dropout(kw["dropout"]), nn.Linear(C * P * D, 1))

            def forward(s, x):                       # x: (B, L, C)
                B, _, C_ = x.shape
                p = x.permute(0, 2, 1).unfold(-1, s.pl, s.st)   # (B, C, P, pl)
                z = s.embed(p) + s.pos                          # (B, C, P, D)
                z = s.enc(z.reshape(B * C_, z.shape[2], z.shape[3]))
                return s.head(z.reshape(B, -1)).squeeze(-1)

        return Net()

    def fit(self, X, y):
        import torch
        torch.manual_seed(self.seed)
        self.mu_, self.sd_ = X.mean((0, 1)), X.std((0, 1)) + 1e-6
        self.ym_, self.ys_ = float(y.mean()), float(y.std() + 1e-6)
        Xt = torch.tensor((X - self.mu_) / self.sd_, dtype=torch.float32)
        yt = torch.tensor((y - self.ym_) / self.ys_, dtype=torch.float32)
        self.net_ = self._net(X.shape[1], X.shape[2])
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.wd)
        loss_fn = torch.nn.MSELoss()
        for _ in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                loss_fn(self.net_(Xt[b]), yt[b]).backward()
                opt.step()
        return self

    def predict(self, X):
        import torch
        self.net_.eval()
        with torch.no_grad():
            Xt = torch.tensor((X - self.mu_) / self.sd_, dtype=torch.float32)
            return self.net_(Xt).numpy() * self.ys_ + self.ym_


class ChronosZeroShot:
    """Pretrained Chronos-Bolt applied to the (imputed) mood channel only, no
    training. Needs `pip install chronos-forecasting` and internet access to
    download the weights from Hugging Face on first use."""
    name = "chronos"
    accepts_nan = False

    def __init__(self, model="amazon/chronos-bolt-tiny", horizon=7):
        self.model, self.H = model, horizon

    def fit(self, X, y):
        return self                      # zero-shot: nothing to train

    def predict(self, X):
        import torch
        from chronos import BaseChronosPipeline
        if not hasattr(self, "pipe_"):
            self.pipe_ = BaseChronosPipeline.from_pretrained(
                self.model, device_map="cpu", torch_dtype=torch.float32)
        ctx = torch.tensor(X[:, :, MOOD_IDX], dtype=torch.float32)
        q, _ = self.pipe_.predict_quantiles(context=ctx, prediction_length=self.H,
                                            quantile_levels=[0.1, 0.5, 0.9])
        self.last_quantiles_ = q.numpy()          # (N, H, 3): keep for uncertainty
        return q[:, :, 1].mean(dim=1).numpy()


REGISTRY = {c.name: c for c in (Naive, Ridge, HGB, PatchTST, ChronosZeroShot)}
