"""Run:  python tests/test_pipeline.py   (no PyTorch needed)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from moodlab import data as D                                   # noqa: E402
from moodlab.impute import FFillImpute, LinearImpute, MeanImpute, mask_and_score  # noqa: E402
from moodlab.models import HGB, Naive, Ridge                    # noqa: E402

df = D.load(Path(__file__).parents[1] / "data" / "toy_daily_wellbeing.csv")
X, y, pid, end_day = D.make_windows(df)

# windows
assert X.shape[1:] == (21, 12) and len(X) == len(y) == len(pid)
assert np.isfinite(y).all()

for fs, n in (("form", 5), ("sensors", 8), ("both", 12)):
    assert D.make_windows(df, features=fs)[0].shape[2] == n, fs

# people split: nobody on both sides
for tr, te in D.split_people(pid):
    assert not set(pid[tr]) & set(pid[te])

# time split: every test target is after every train target
for tr, te in D.split_time(end_day):
    assert (end_day[tr] + 7).max() < (end_day[te] + 1).min() + 1

# imputers remove all NaN and leave observed cells untouched
for cls in (MeanImpute, FFillImpute, LinearImpute):
    imp = cls().fit(X)
    Xi = imp.transform(X)
    assert not np.isnan(Xi).any(), cls.name
    obs = np.isfinite(X)
    assert np.allclose(Xi[obs], X[obs]), cls.name
    assert np.isfinite(mask_and_score(imp, X))

# sklearn forecasters run
Xi = LinearImpute().fit(X).transform(X)
for m in (Naive(), Ridge()):
    assert np.isfinite(m.fit(Xi, y).predict(Xi)).all()
assert np.isfinite(HGB().fit(X, y).predict(X)).all()      # HGB takes NaN directly
print("all tests passed")
