"""Shared experiment runner: split x imputer x forecaster grid.

Used by run_experiments.py (the full grid) and by the three scripts in
experiments/, which only pre-set which imputers and models to run.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data as D
from .impute import REGISTRY as IMPUTERS, mask_and_score
from .models import REGISTRY as MODELS

ROOT = Path(__file__).resolve().parents[1]          # the extensions/ folder

LOW_MOOD = 3.0


def metrics(y, p):
    out = {"MAE": float(np.mean(np.abs(y - p))), "RMSE": float(np.sqrt(np.mean((y - p) ** 2)))}
    low = y < LOW_MOOD
    out["AUC_low_mood"] = float(roc_auc_score(low, -p)) if 0 < low.sum() < len(low) else np.nan
    return out


def main(argv=None, **defaults):
    """Parse CLI flags and run the grid. `defaults` lets an experiment script
    pre-set flags (imputers, models, out) while keeping every flag overridable."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "toy_daily_wellbeing.csv"))
    ap.add_argument("--features", default="both", help="form | sensors | both (comma list runs each)")
    ap.add_argument("--splits", default="people,time")
    ap.add_argument("--imputers", default="none,mean,ffill,linear")
    ap.add_argument("--models", default="naive,ridge,hgb")
    ap.add_argument("--L", type=int, default=21)
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.set_defaults(**defaults)
    a = ap.parse_args(argv)

    for feats in a.features.split(","):
        print(f"\n################ feature set: {feats} ################")
        run(a, feats)


def run(a, feats):
    df = D.load(a.data)
    X, y, pid, end_day = D.make_windows(df, L=a.L, H=a.H, features=feats)
    print(f"windows: {X.shape}  people: {len(set(pid))}  "
          f"cells missing: {np.isnan(X).mean():.1%}  low-mood rate: {(y < LOW_MOOD).mean():.1%}")

    rows, imp_rows = [], []
    for split in a.splits.split(","):
        folds = list(D.split_people(pid) if split == "people" else D.split_time(end_day, a.H))
        preds = {}                                  # (imputer, model) -> (idx, pred)
        for f, (tr, te) in enumerate(folds):
            for iname in a.imputers.split(","):
                imp = IMPUTERS[iname]().fit(X[tr])
                Xtr, Xte = imp.transform(X[tr]), imp.transform(X[te])
                imp_rows.append(dict(split=split, fold=f, imputer=iname,
                                     rmse_masked=mask_and_score(imp, X[te])))
                for mname in a.models.split(","):
                    m = MODELS[mname]()
                    if iname == "none" and not m.accepts_nan:
                        continue
                    p = m.fit(Xtr, y[tr]).predict(Xte)
                    preds.setdefault((iname, mname), []).append((te, p))
        for (iname, mname), parts in preds.items():
            idx = np.concatenate([i for i, _ in parts])
            p = np.concatenate([q for _, q in parts])
            rows.append(dict(split=split, imputer=iname, model=mname, n=len(idx),
                             **metrics(y[idx], p)))

    res = pd.DataFrame(rows).round(3)
    imp = (pd.DataFrame(imp_rows).groupby(["split", "imputer"], as_index=False)["rmse_masked"]
           .mean().round(3))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    res.insert(0, "features", feats)
    res.to_csv(Path(a.out) / f"forecast_results_{feats}.csv", index=False)
    imp.to_csv(Path(a.out) / f"imputation_results_{feats}.csv", index=False)

    for split in res.split.unique():
        print(f"\n=== forecast MAE (lower is better), split = {split} ===")
        print(res[res.split == split].pivot(index="model", columns="imputer", values="MAE").to_string())
        print(f"--- AUC for detecting low mood (higher is better) ---")
        print(res[res.split == split].pivot(index="model", columns="imputer", values="AUC_low_mood").to_string())
    print("\n=== imputation error on hidden cells (standardised RMSE, lower is better) ===")
    print(imp.pivot(index="imputer", columns="split", values="rmse_masked").to_string())

