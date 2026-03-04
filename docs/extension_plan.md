# Daily Wellbeing Forecast: extension plan

## Data dictionary

The extension expects one row per person per day with these columns (see
`extensions/data/toy_daily_wellbeing.csv`):

| Group | Columns | Source |
|---|---|---|
| Identifiers | `pid`, `day` | |
| **Daily form** (Phase 1) | `meals_eaten`, `hours_outside`, `social_contacts`, `caffeine_cups`, plus `mood_1to5` | self-report |
| **Sensors** (Phase 2) | `sleep_hours`, `steps`, `screen_minutes`, `night_screen_minutes`, `unlocks`, `places_visited`, `time_at_home_frac` | app / wearable |

To add form items (eating out, exercise, alcohol, medication taken, and so on), append the
column name to `FORM` in `extensions/moodlab/data.py`. Nothing else changes. A skipped form
leaves all its fields empty; the toy data simulates this (12% of days).

- To use the **base repo's daily panel** (output of notebook 02), rename its columns and
  edit the `SENSORS` / `MOOD` lists at the top of `extensions/moodlab/data.py`.
- Mood is 1 to 10 in the base repo and 1 to 5 in the toy file. Change `LOW_MOOD` in
  `run_experiments.py` (default 3.0) to match your scale.
- Leave missing values empty. Do not fill them yourself; the imputers do that, inside each
  fold, so the comparison stays fair.
