"""Toy passive-sensing + daily-mood dataset (synthetic, for pipeline development).

One row per participant-day. Mimics the shape of real data: person-specific
baselines, weekday/weekend rhythm, missing days, and slow mood dips that show
up first in behaviour (less sleep/steps/places, more screen time at night).
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(7)
N_OFFICE, N_UNI, DAYS = 12, 8, 56
rows = []

for i in range(N_OFFICE + N_UNI):
    pid = f"P{i+1:02d}"
    group = "office" if i < N_OFFICE else "uni"
    # person-level baselines
    b = dict(sleep=rng.normal(7.0, 0.7), steps=rng.normal(7500, 2000),
             screen=rng.normal(240, 60), places=rng.normal(4, 1),
             home=rng.normal(0.62, 0.08), mood=rng.normal(3.6, 0.4),
             outside=rng.normal(2.0, 0.5), social=rng.normal(6, 1.5))
    # 0-2 low-mood episodes of 7-14 days
    episodes = [(s, s + rng.integers(7, 15)) for s in
                rng.choice(np.arange(10, DAYS - 14), size=rng.integers(0, 3), replace=False)]
    dip, mood_ar = 0.0, 0.0
    for d in range(DAYS):
        in_ep = any(s <= d < e for s, e in episodes)
        dip = 0.85 * dip + 0.15 * (1.0 if in_ep else 0.0)         # smooth ramp up/down
        weekend = (d % 7) in (5, 6)
        lag_dip = 0.85 * dip                                       # behaviour leads mood
        sleep = b["sleep"] + (0.8 if weekend else 0) - 1.2 * lag_dip + rng.normal(0, 0.6)
        steps = b["steps"] * (0.85 if weekend and group == "office" else 1.0) * (1 - 0.35 * lag_dip) + rng.normal(0, 1200)
        screen = b["screen"] * (1 + 0.4 * lag_dip) + rng.normal(0, 40)
        night_screen = max(0, 25 + 60 * lag_dip + rng.normal(0, 15))
        places = max(1, b["places"] - 2.0 * lag_dip + (0 if group == "uni" else -0.8 * weekend) + rng.normal(0, 0.8))
        home = np.clip(b["home"] + (0.12 if weekend else 0) + 0.18 * lag_dip + rng.normal(0, 0.05), 0, 1)
        # daily self-report FORM (what people would fill in before any app exists)
        meals = int(np.clip(round(3 - 1.2 * lag_dip + rng.normal(0, 0.6)), 0, 4))
        outside = max(0, b["outside"] - 1.5 * lag_dip + (0.8 if weekend else 0) + rng.normal(0, 0.6))
        social = max(0, round(b["social"] - 3 * lag_dip + rng.normal(0, 1.5)))
        caffeine = max(0, round(2 + 1.0 * lag_dip + rng.normal(0, 0.8)))
        unlocks = max(5, 60 + 0.12 * screen + rng.normal(0, 12))
        mood_ar = 0.6 * mood_ar + rng.normal(0, 0.35)
        mood = np.clip(b["mood"] - 1.4 * dip + 0.15 * (weekend) + 0.3 * mood_ar, 1, 5)
        row = dict(pid=pid, group=group, day=d, weekday=d % 7,
                   sleep_hours=sleep, steps=steps, screen_minutes=screen,
                   night_screen_minutes=night_screen, unlocks=unlocks,
                   places_visited=round(places), time_at_home_frac=home,
                   meals_eaten=meals, hours_outside=outside,
                   social_contacts=social, caffeine_cups=caffeine,
                   mood_1to5=round(mood))
        # realistic missingness: sensors drop out, survey skipped
        for c in ["sleep_hours", "steps", "screen_minutes", "night_screen_minutes",
                  "unlocks", "places_visited", "time_at_home_frac"]:
            if rng.random() < 0.06: row[c] = np.nan
        if rng.random() < 0.15: row["mood_1to5"] = np.nan
        if rng.random() < 0.12:   # skipped the daily form: all form fields missing together
            for c in ["meals_eaten", "hours_outside", "social_contacts", "caffeine_cups"]:
                row[c] = np.nan
        rows.append(row)

df = pd.DataFrame(rows).round(2)
# labels: next-7-day mean mood is low (<3) -> what a forecaster would predict
df["mood_next7_mean"] = (df.groupby("pid")["mood_1to5"]
                           .transform(lambda s: s[::-1].rolling(7, min_periods=3).mean()[::-1].shift(-1)))
df["low_mood_next_week"] = (df["mood_next7_mean"] < 3).astype("float").where(df["mood_next7_mean"].notna())
df.to_csv("toy_sensing_mood.csv", index=False)
print(df.shape, "participants:", df.pid.nunique())
print(df.groupby("group").size())
print("low-mood-next-week rate:", df.low_mood_next_week.mean().round(3))
print("missing % per column:\n", (df.isna().mean() * 100).round(1).to_string())
