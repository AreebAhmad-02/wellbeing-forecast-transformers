"""Data loading, windowing and train/test splits.

One row per participant-day. A *window* is L days of history (all channels);
the target is the mean mood over the next H days.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

SENSORS = ["sleep_hours", "steps", "screen_minutes", "night_screen_minutes",
           "unlocks", "places_visited", "time_at_home_frac"]
# Daily self-report form (available from day 1, before any app is installed)
FORM = ["meals_eaten", "hours_outside", "social_contacts", "caffeine_cups"]
MOOD = "mood_1to5"
FEATURE_SETS = {"form": FORM, "sensors": SENSORS, "both": FORM + SENSORS}
MOOD_IDX = -1          # mood is always the LAST channel


def load(path):
    df = pd.read_csv(path)
    return df.sort_values(["pid", "day"]).reset_index(drop=True)


def make_windows(df, L=21, H=7, min_obs=3, features="both"):
    """`features` is "form", "sensors" or "both". Mood history is always included
    as the last channel (people rate their mood in every phase).

    Return X (N,L,C) with NaNs kept, y (N,), pid (N,), end_day (N,).

    y = mean of the mood ratings actually observed in the next H days;
    windows with fewer than `min_obs` observed future ratings are dropped.
    """
    X, y, pid, end_day = [], [], [], []
    channels = FEATURE_SETS[features] + [MOOD]
    for p, g in df.groupby("pid"):
        arr = g[channels].to_numpy(float)
        mood = g[MOOD].to_numpy(float)
        days = g["day"].to_numpy()
        for t in range(L, len(g) - H + 1):
            fut = mood[t:t + H]
            if np.isfinite(fut).sum() < min_obs:
                continue
            X.append(arr[t - L:t])
            y.append(np.nanmean(fut))
            pid.append(p)
            end_day.append(days[t - 1])
    return np.stack(X), np.array(y), np.array(pid), np.array(end_day)


def split_people(pid, n_splits=5, seed=0):
    """Leave-people-out: no participant appears on both sides.
    Answers: does it work for someone the model has never seen?"""
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from gkf.split(np.zeros(len(pid)), groups=pid)


def split_time(end_day, H=7, frac=0.6):
    """Same people, future weeks: train on the first `frac` of the study,
    test on targets that fall entirely after the cut-off.
    Answers: does it keep working for the same person as time passes?"""
    cut = int(frac * (end_day.max() + 1 + H))
    tr = np.where(end_day + H < cut)[0]
    te = np.where(end_day + 1 >= cut)[0]
    yield tr, te
