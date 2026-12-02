# Wellbeing Forecast Transformers: extension plan

Project name: **Wellbeing Forecast Transformers** (forked from `smartphone-mood-prediction`; the
name changed because the project is no longer phone-only).

## 0. Project phases

| Phase | Who provides what | Goal |
|---|---|---|
| **1. Form only (no app)** | People fill in a short **daily form**: mood, meals, time outside / going out, social contacts, caffeine, and similar lifestyle items. | Build a **baseline**: how well can daily lifestyle alone forecast the next week's mood? |
| **2. App installed** | The app adds passive **smartphone/wearable sensors** (sleep, steps, screen, places, time at home). The form continues. | Show what the sensors add **on top of** the form. |
| **3. Personalized** | Models adapt to each person's own history. | Early-warning that fits the individual. |

The code supports this directly: `--features form` is the Phase 1 baseline, `--features
sensors` is sensors alone, `--features both` is Phase 2. The headline question is whether
`both` beats `form`; if it does not, the app adds little over a form people already fill in.

# Extension plan: pretrained models, missing-data handling, transformer forecasting

This document describes the extension added to the original pipeline (notebooks 01–09,
XGBoost vs LSTM, walk-forward CV). The original README ends by saying that with more
patients "learned representations (LSTM or transformer-based)" would likely win. This
extension tests that claim with small, honest experiments.

## 1. What the base repo already gives you

| Need | Already in the base | Notebook |
|---|---|---|
| Daily panel from raw timestamped events | yes | 02 |
| Missingness analysis (40% of mood days missing) | yes | 03 |
| Outlier handling | yes | 04 |
| Imputation comparison | yes | 05 |
| Windowed features | yes | 06 |
| XGBoost vs LSTM, walk-forward CV | yes | 07, 08 |
| Metric analysis, baselines (naive, rolling-5) | yes | 09 |

Everything below reuses those outputs. Nothing in the original notebooks is changed.

## 2. What the extension adds (`extensions/`)

| Idea | Implementation | File |
|---|---|---|
| Missing-data handling | none / mean / forward-fill / linear / **SAITS** (transformer imputer, PyPOTS) | `extensions/moodlab/impute.py` |
| Transformer forecaster | small **PatchTST**-style model, channel-independent patches | `extensions/moodlab/models.py` |
| Pretrained forecaster | **Chronos-Bolt**, zero-shot on the mood channel | `extensions/moodlab/models.py` |
| Simple baselines for fairness | naive (last 7 days), ridge, gradient boosting | `extensions/moodlab/models.py` |
| Two honest splits | leave-people-out and same-people-future-weeks | `extensions/moodlab/data.py` |
| One command to run the grid | split x imputer x model | `extensions/run_experiments.py` |

## 3. Research questions

1. **Imputation.** Does a transformer imputer (SAITS) recover hidden values better than
   linear interpolation or forward-fill? (Measured by hiding 15% of observed cells.)
2. **Imputation to forecast.** Does better imputation lead to better mood forecasts, or
   does the forecaster not care?
3. **Transformer vs simple.** Does PatchTST beat the naive baseline, ridge and gradient
   boosting at this sample size?
4. **Pretrained vs trained.** Does zero-shot Chronos beat a transformer trained on ~20-30
   people?
5. **Form vs app.** How much does the daily form alone forecast, and what do the phone
   sensors add on top? (`--features form` vs `both`.)
6. **Generalization.** Do the answers differ for an unseen person versus the same person
   in future weeks?

A negative answer to 3 and 4 is a publishable result. Small clinical cohorts often favour
simple methods, as the base repo's own results show.

## 4. How to run it

```bash
cd extensions
pip install -r requirements.txt
python run_experiments.py --features form,sensors,both   # fast, no PyTorch, toy file
python run_experiments.py --data data/your_daily_panel.csv \
    --imputers none,mean,ffill,linear,saits \
    --models naive,ridge,hgb,patchtst,chronos
```

Results are written to `extensions/results/`.

## 5. Connecting your own data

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

## 6. Validity rules (do not break these)

- Fit imputers on **training windows only**.
- Impute **inside each window**, never across the whole series (that leaks the future).
- Split by **person** for the unseen-person test.
- Always report the **naive baseline**. If a model cannot beat it, say so.
- Report spread across people, not just a pooled average.
- The toy data is synthetic. Use it to check the code runs, not to draw conclusions.

## 7. Status

| Component | Status |
|---|---|
| Windows, splits, imputers (mean, ffill, linear), naive, ridge, gradient boosting | Tested on the toy file (`tests/`) |
| SAITS imputer, PatchTST, Chronos | Run end to end on the toy file (CPU, `experiments/01` to `03`). Results are toy-data only; not yet run on real participants. |

If PyPOTS' API differs in your installed version, only `SAITSImpute` needs editing.

## 8. Roadmap

1. Run the grid on the toy file; then on your real data.
2. Personalization: pretrain on everyone, fine-tune on each person's first weeks.
3. Conformal prediction on top of Chronos quantiles; let the model abstain when unsure.
4. Per-person drift detector (z-score against own baseline) as an extra baseline.
5. Multi-group analysis (office vs university) once the real data is in.

## 9. Credits

Base repo: CharalamposGiannakis/smartphone-mood-prediction (MIT).
Building blocks: PyPOTS/SAITS (BSD-3), PatchTST (Apache-2.0, idea only), Chronos (Apache-2.0).
