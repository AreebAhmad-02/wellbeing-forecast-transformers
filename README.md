# Wellbeing Forecast Transformers

Forecast a person's mood over the **next 7 days** from the **last 21 days** of daily self-reports (mood, eating, time outside, social contact, caffeine) and, in Phase 2, passive phone/wearable sensors. The project tests three modern techniques against simple baselines and always asks two questions:

1. **Unseen person:** does it work for someone the model has never seen?
2. **Future weeks:** does it keep working for the same person as time passes?

> **Status: pipeline stage.** Nothing has been run on real participants. Everything was tested only on a **synthetic toy dataset**, which checks that the code runs and says nothing about real people. SAITS, PatchTST and Chronos have run on the toy data only.



## Installation

```bash
git clone https://github.com/AreebAhmad-02/wellbeing-forecast-transformers.git
cd wellbeing-forecast-transformers/extensions
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_pipeline.py                        # sanity check, should print "all tests passed"
```

`requirements.txt` includes `torch`, `pypots` and `chronos-forecasting`. If you only want the baselines and the simple imputers, install `numpy pandas scikit-learn` and skip the rest.

## How to run

All commands run from the `extensions/` folder. The default data is the synthetic toy file `data/toy_daily_wellbeing.csv`.

**Baselines only (fast, no PyTorch):**

```bash
python run_experiments.py --features form,sensors,both
```

**Experiment 1: missing-data handling (needs** `torch pypots` **for SAITS):**

```bash
python experiments/01_imputation.py
```

**Experiment 2: transformer forecasting (needs** `torch`**):**

```bash
python experiments/02_transformer_forecast.py
```

**Experiment 3: Chronos zero-shot (needs** `torch chronos-forecasting` **and internet on first run):**

```bash
python experiments/03_pretrained_chronos.py
```

**Full grid, every imputer and model:**

```bash
python run_experiments.py --features form,both \
    --imputers none,mean,ffill,linear,saits \
    --models naive,ridge,hgb,patchtst,chronos
```

**Options** (same for every script):


| Flag         | Meaning                                          | Default                               |
| ------------ | ------------------------------------------------ | ------------------------------------- |
| `--features` | `form`, `sensors`, `both` (comma list runs each) | `both`                                |
| `--splits`   | `people` (unseen person), `time` (future weeks)  | `people,time`                         |
| `--data`     | path to your daily panel CSV                     | toy dataset                           |
| `--imputers` | `none,mean,ffill,linear,saits`                   | per experiment                        |
| `--models`   | `naive,ridge,hgb,patchtst,chronos`               | per experiment                        |
| `--L`, `--H` | history length and forecast horizon in days      | `21`, `7`                             |
| `--out`      | output folder                                    | `results/` or `results/<experiment>/` |


**Outputs:** `forecast_results_<features>.csv` (MAE, RMSE and AUC for low mood per split, imputer and model) and `imputation_results_<features>.csv` (error on hidden cells). To use your own data, follow the data dictionary in [docs/extension_plan.md](docs/extension_plan.md).

## Experiments


| #   | Experiment              | Technique                                                           | Script                                                                            |
| --- | ----------------------- | ------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| 1   | Missing-data handling   | none / mean / forward-fill / linear / **SAITS** transformer imputer | `[01_imputation.py](extensions/experiments/01_imputation.py)`                     |
| 2   | Transformer forecasting | small **PatchTST**-style model, trained on our data                 | `[02_transformer_forecast.py](extensions/experiments/02_transformer_forecast.py)` |
| 3   | Pretrained forecasting  | **Chronos-Bolt**, zero-shot on the mood channel                     | `[03_pretrained_chronos.py](extensions/experiments/03_pretrained_chronos.py)`     |


Each experiment is compared with the same baselines: **naive** (mean of the last 7 days), **ridge** and **gradient boosting**. Method details, formulas and architecture diagrams are in [docs/methods.md](docs/methods.md).

## Results so far (toy data only)

20 simulated people x 56 days from `extensions/scripts/make_toy_dataset.py`, feature set `both`. These numbers show that every experiment runs end to end and what the result tables look like; differences between models reflect how the generator was written, not real people. Single run, no confidence intervals.

**Experiment 1: imputation error on hidden cells** (15% of known cells hidden; standardized RMSE, lower is better):

| Imputer | Unseen person | Future weeks |
| --- | --- | --- |
| **SAITS** | **0.835** | **0.850** |
| Linear | 0.889 | 0.918 |
| Forward-fill | 1.012 | 1.044 |
| Mean | 1.044 | 1.129 |

SAITS recovers hidden values best, but forecast error barely changes with the imputer (naive MAE 0.27 to 0.28 across all of them).

**Experiments 2 and 3: forecast error** (MAE, lower is better; all models on linearly imputed windows):

| Model | Unseen person | Future weeks |
| --- | --- | --- |
| Chronos-Bolt tiny (zero-shot) | **0.237** | **0.226** (ties naive) |
| Naive (last 7 days) | 0.271 | **0.226** |
| Gradient boosting | 0.345 | 0.281 |
| Ridge | 0.339 | 0.371 |
| PatchTST (trained) | 0.429 | 0.398 |

Only the pretrained Chronos beats the naive baseline, and only for an unseen person. The trained PatchTST is the worst model in both splits: with about 20 people it overfits. Chronos also has a lower low-mood AUC than naive (0.89 vs 0.90, and 0.84 vs 0.91 for future weeks). Full tables: [docs/toy_results.md](docs/toy_results.md); raw output in `extensions/results/`.

## Project phases and roadmap


| Phase                         | Input                               | Question                                                         |
| ----------------------------- | ----------------------------------- | ---------------------------------------------------------------- |
| **1. Form only**              | daily form                          | how well does lifestyle alone forecast mood? (`--features form`) |
| **2. Form + sensors**         | form + sleep, steps, screen, places | what do the sensors add? (`--features both`)                     |
| **3. Personalized** (planned) | longer history                      | per-person fine-tuning, conformal intervals, drift alerts        |


Next: run all three experiments on real participants, with repeats and confidence intervals.

## Repository layout

```
extensions/   moodlab/ (data, impute, models, runner), experiments/, scripts/, tests/, data/, results/
docs/         methods.md, extension_plan.md, toy_results.md, original_project_readme.md
notebooks/ src/ figures/ outputs/   original upstream project
```



## References

- Du, Cote, Liu. *SAITS: Self-Attention-based Imputation for Time Series.* 2023. [arXiv:2202.08516](https://arxiv.org/abs/2202.08516)
- Nie et al. *A Time Series is Worth 64 Words (PatchTST).* ICLR 2023. [arXiv:2211.14730](https://arxiv.org/abs/2211.14730)
- Ansari et al. *Chronos: Learning the Language of Time Series.* 2024. [arXiv:2403.07815](https://arxiv.org/abs/2403.07815)

- [CharalamposGiannakis/smartphone-mood-prediction](https://github.com/CharalamposGiannakis/smartphone-mood-prediction) 

 MIT licensed ([LICENSE](LICENSE))