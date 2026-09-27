# Wellbeing Forecast Transformers

Forecast a person's mood over the **next 7 days** from the **last 21 days** of daily self-reports (mood, eating, going out, social contact, caffeine) and, in Phase 2, passive phone/wearable sensors. The project compares three modern techniques (transformer imputation, transformer forecasting, pretrained forecasting) against simple baselines, and always asks:

1. **Unseen person:** does it work for someone the model has never seen?
2. **Future weeks:** does it keep working for the same person as time passes?

> **Project status: planning and pipeline stage.** No experiments have been run on real participants yet. All code was tested only on a **synthetic toy dataset**, which checks that the pipeline runs and says nothing about real people. The transformer components (SAITS, PatchTST, Chronos) are written but have not been run at all. The results in section 9 are toy-data results and are not findings.

> Forked from [CharalamposGiannakis/smartphone-mood-prediction](https://github.com/CharalamposGiannakis/smartphone-mood-prediction) (MIT). The original README is kept at [docs/original_project_readme.md](docs/original_project_readme.md). Math below renders on GitHub.

---

## 1. Project phases

| Phase | Input | Goal | Flag |
|---|---|---|---|
| **1. Form only** (no app) | daily form: mood, meals, hours outside, social contacts, caffeine | baseline from lifestyle alone | `--features form` |
| **2. Form + sensors** (app installed) | form + sleep, steps, screen, night screen, unlocks, places, time at home | what do sensors add over the form? | `--features both` |
| **3. Personalized** (planned) | same, longer history | per-person adaptation, uncertainty, drift alerts | not built |

Phase comparison: $\Delta_{\text{app}} = \text{MAE}_{\text{form}} - \text{MAE}_{\text{both}}$. If $\Delta_{\text{app}} \approx 0$, the app adds little over a form people already fill in.

---

## 2. Problem formulation

For person $i \in \{1,\dots,N\}$ and day $t$, let $x_{i,t} \in \mathbb{R}^{C}$ be the daily channels (form items and sensor summaries) and $y_{i,t} \in \{1,\dots,5\}$ the self-rated mood, always the last channel. Missing entries are tracked by a mask $m_{i,t,c} \in \{0,1\}$ ($1$ = observed). Each sample is a window of $L=21$ days:

$$X_{i,t} = \big[x_{i,t-L+1},\dots,x_{i,t}\big] \in \mathbb{R}^{L\times C}$$

with target the mean of the observed moods over the next $H=7$ days (at least 3 must be observed):

$$z_{i,t} = \frac{\sum_{h=1}^{H} m^{\text{mood}}_{i,t+h}\, y_{i,t+h}}{\sum_{h=1}^{H} m^{\text{mood}}_{i,t+h}}$$

A forecaster is a function $f_\theta : \mathbb{R}^{L\times C} \to \mathbb{R}$ with prediction $\hat z_{i,t} = f_\theta(\tilde X_{i,t})$, where $\tilde X$ is the window after imputation. "Low mood" is defined as $z < 3$.

```mermaid
flowchart LR
    A["Daily form (Phase 1)"] --> D["Daily panel: one row per person per day"]
    B["App sensors (Phase 2)"] --> D
    D --> E["21-day windows with missing values"]
    E --> F["Imputation: none / mean / ffill / linear / SAITS"]
    F --> G["Forecaster: naive / ridge / HGB / PatchTST / Chronos"]
    G --> H["Next-7-day mood"]
    H --> I["Evaluation: unseen person and future weeks"]
```

---

## 3. Baselines (always reported)

**Naive.** Mean of the last 7 observed moods in the window; any learned model must beat it:
$$\hat z^{\text{naive}}_{i,t} = \frac{1}{|\mathcal O|}\sum_{s=t-6}^{t} m^{\text{mood}}_{i,s}\, y_{i,s}$$

**Ridge regression** on summary features $\phi(X)$ per channel: mean of last 7 days $\bar x_{7}$, mean of the previous 7 days $\bar x_{7}'$, their difference, the std of the last 7 days, and the last value.
$$\hat\theta = \arg\min_\theta \sum_{n} \big(z_n - \theta^\top \phi(X_n)\big)^2 + \alpha \lVert\theta\rVert_2^2$$
$\alpha$ chosen by cross-validation over $[10^{-2}, 10^{3}]$.

**Gradient boosting (HistGradientBoosting)** on the same features. It is an additive model $F_M(\phi)=\sum_{m=1}^{M}\nu\, h_m(\phi)$ of shallow trees ($\nu=0.05$, depth 3, 200 rounds). It accepts missing values natively by learning a default branch for NaN, so it is the one model that can run with *no imputation*.

---

## 4. Experiment 1: missing-data handling

Real data has gaps (skipped forms, sensor dropouts). All imputers are fit on **training windows only** and work **inside each 21-day window**, so nothing leaks from the future.

| Method | Formula |
|---|---|
| Mean | $\hat x_{t,c} = \mu_c$ (training mean) |
| Forward-fill | $\hat x_{t,c} = x_{s,c}$, $s=\max\{s<t : m_{s,c}=1\}$ |
| Linear | $\hat x_{t,c} = x_{a,c} + \frac{t-a}{b-a}\,(x_{b,c}-x_{a,c})$, $a<t<b$ nearest observed |
| **SAITS** | self-attention transformer, below |

**SAITS** (Du, Cote & Liu, 2023) uses stacked self-attention blocks with two training tasks. In the *masked imputation task (MIT)*, a random subset of observed values is hidden and must be recovered; in the *observed reconstruction task (ORT)*, observed values must be reproduced. Training minimizes
$$\mathcal L_{\text{SAITS}} = \mathcal L_{\text{ORT}} + \mathcal L_{\text{MIT}},\qquad \mathcal L_{\text{ORT}}=\frac{\sum m\,\lvert \tilde x - x\rvert}{\sum m},\quad \mathcal L_{\text{MIT}}=\frac{\sum \iota\,\lvert \tilde x - x\rvert}{\sum \iota}$$
where $\iota$ marks the artificially hidden cells. Scaled dot-product attention inside each block:
$$\text{Attn}(Q,K,V)=\text{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)V$$
The final window keeps observed values and fills only gaps: $\hat X = m\odot X + (1-m)\odot \tilde X$.

```mermaid
flowchart LR
    X["Window with gaps + mask"] --> B1["Self-attention block 1"]
    B1 --> R1["First estimate"]
    R1 --> B2["Self-attention block 2"]
    B2 --> R2["Second estimate"]
    R1 --> W["Learned weighted combination"]
    R2 --> W
    W --> O["Fill gaps only: keep observed values"]
```

**Direct test of an imputer:** hide 15% of observed cells $\mathcal H$ and measure standardized RMSE ($\sigma_c$ = training std):
$$\text{RMSE}_{\text{imp}}=\sqrt{\frac{1}{|\mathcal H|}\sum_{(t,c)\in\mathcal H}\Big(\frac{\hat x_{t,c}-x_{t,c}}{\sigma_c}\Big)^2}$$

Repos: [WenjieDu/PyPOTS](https://github.com/WenjieDu/PyPOTS) (BSD-3, ~2.1k stars), [WenjieDu/SAITS](https://github.com/WenjieDu/SAITS) (MIT, ~520 stars). Paper: [arXiv:2202.08516](https://arxiv.org/abs/2202.08516). Code: `SAITSImpute` in [`extensions/moodlab/impute.py`](extensions/moodlab/impute.py).

---

## 5. Experiment 2: transformer forecasting (PatchTST-style)

Each channel $c$'s 21-day history $x^{(c)}\in\mathbb R^{L}$ is cut into overlapping **patches** of length $P=3$ and stride $s=1$:
$$p^{(c)}_j = x^{(c)}_{(j-1)s+1:(j-1)s+P},\quad j=1,\dots,N_p,\qquad N_p=\Big\lfloor\frac{L-P}{s}\Big\rfloor+1 = 19$$
Each patch is embedded and given a learned position:
$$u^{(c)}_j = W_P\,p^{(c)}_j + W_{\text{pos}}[j],\qquad W_P\in\mathbb R^{D\times P}$$
**Channel independence:** one transformer encoder (shared weights, 2 layers, 4 heads, $D=32$) is applied to every channel's sequence $U^{(c)}\in\mathbb R^{N_p\times D}$ separately, giving $Z^{(c)}$. A linear head on all concatenated outputs predicts the target:
$$\hat z = w^\top\,\text{vec}\big(Z^{(1)},\dots,Z^{(C)}\big)+b$$
Training minimizes MSE on standardized targets with AdamW (lr $10^{-3}$, weight decay $10^{-2}$, dropout 0.2). Capacity is kept small on purpose: with about 20 people a large model memorizes individuals.
$$\mathcal L=\frac1n\sum_n(\hat z_n-z_n)^2$$

```mermaid
flowchart LR
    X["Window: 21 days x C channels"] --> S["Split each channel into 19 overlapping patches of 3 days"]
    S --> E["Patch embedding + position"]
    E --> T["Shared transformer encoder, 2 layers"]
    T --> F["Concatenate all channels"]
    F --> H["Linear head"]
    H --> Z["Next-7-day mood"]
```

This is our own compact variant of the idea. The official model also uses instance normalization and a per-channel forecasting head. Repos: [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) (Apache-2.0, ~2.8k stars), [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) (MIT, ~13k stars). Paper: [arXiv:2211.14730](https://arxiv.org/abs/2211.14730). Code: `PatchTST` in [`extensions/moodlab/models.py`](extensions/moodlab/models.py).

---

## 6. Experiment 3: pretrained zero-shot forecasting (Chronos)

A model pretrained on a very large collection of time series is applied with **no training** on our cohort. The original Chronos scales a series by $s=\frac1L\sum_i\lvert x_i\rvert$, quantizes $x_i/s$ into bins, and trains a T5 language model on the token sequence with cross-entropy. The **Chronos-Bolt** variant we use is patch-based and outputs forecast **quantiles** directly. We feed only the (imputed) mood channel $y_{t-L+1:t}$ and read the $\tau\in\{0.1,0.5,0.9\}$ forecasts for $h=1..H$:
$$\hat z^{\text{Chronos}}=\frac1H\sum_{h=1}^{H}\hat q_{0.5}(t+h),\qquad \text{interval}=\Big[\frac1H\sum_h \hat q_{0.1},\ \frac1H\sum_h \hat q_{0.9}\Big]$$
Quantile models are scored with the pinball loss $\rho_\tau(u)=\max(\tau u,\ (\tau-1)u)$, $u=y-\hat q_\tau$.

```mermaid
flowchart LR
    M["Mood history, 21 days (imputed)"] --> N["Scale and patch"]
    N --> P["Pretrained Chronos-Bolt, frozen"]
    P --> Q["Quantile forecast 10 / 50 / 90 %, next 7 days"]
    Q --> A["Average the median over 7 days = predicted weekly mood"]
    Q --> U["10-90 % band = uncertainty"]
```

Repos: [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) (Apache-2.0, ~6.4k stars), alternative [google-research/timesfm](https://github.com/google-research/timesfm) (Apache-2.0, ~36k stars; not yet wired in). Paper: [arXiv:2403.07815](https://arxiv.org/abs/2403.07815). Code: `ChronosZeroShot` in [`extensions/moodlab/models.py`](extensions/moodlab/models.py). Needs internet on first use to download weights.

---

## 7. Phase 3 (planned)

- **Personalization.** Pretrain on everyone, then fine-tune on person $i$'s first weeks: $\theta_i = \theta - \eta\,\nabla_\theta \mathcal L_i(\theta)$.
- **Conformal prediction** (uncertainty with a coverage guarantee). On a calibration set with scores $s_n=\lvert z_n-\hat z_n\rvert$, take $\hat q$ as the $\lceil(n+1)(1-\alpha)\rceil/n$ empirical quantile; the interval $\hat z\pm\hat q$ covers the truth with probability $\ge 1-\alpha$ (under exchangeability). Time series only approximately satisfy this, so coverage is checked empirically. The model may abstain when the interval is wide.
- **Personal drift detector.** Standardize against the person's own baseline, $d_{i,t,c}=\frac{x_{i,t,c}-\mu_{i,c}}{\sigma_{i,c}}$, then CUSUM $S_t=\max(0,\,S_{t-1}+d_t-k)$ with an alarm when $S_t>h$.

---

## 8. Evaluation protocol

| Split | Definition | Question |
|---|---|---|
| **Unseen person** | 5-fold group CV by person: $\mathcal P_{\text{train}}\cap\mathcal P_{\text{test}}=\varnothing$ | works for a new person? |
| **Future weeks** | cutoff $\tau=\lfloor 0.6\,(T+H)\rfloor$; train windows with $t+H<\tau$, test windows with $t+1\ge\tau$ | keeps working over time? |

Metrics: $\text{MAE}=\frac1n\sum\lvert z-\hat z\rvert$, $\text{RMSE}=\sqrt{\frac1n\sum(z-\hat z)^2}$, **AUC** for detecting low mood ($z<3$) using $-\hat z$ as the score, and skill against the naive baseline:
$$\text{Skill}=1-\frac{\text{MAE}_{\text{model}}}{\text{MAE}_{\text{naive}}}\quad(>0\ \text{means better than naive})$$

**Experiment grid** (`run_experiments.py`): feature set $\in\{\text{form},\text{sensors},\text{both}\}$ x split $\in\{\text{unseen person},\text{future weeks}\}$ x imputer $\in\{\text{none},\text{mean},\text{ffill},\text{linear},\text{SAITS}\}$ x model $\in\{\text{naive},\text{ridge},\text{HGB},\text{PatchTST},\text{Chronos}\}$.

Rules that keep results honest: imputers fit on training data only; imputation inside each window; split by person; always report the naive baseline; the toy data is synthetic, so it only checks that code runs.

---

## 9. Results on the toy dataset (synthetic, not real people)

> **These numbers come from `extensions/data/toy_daily_wellbeing.csv`: 20 simulated people x 56 days (580 windows), generated by `extensions/scripts/make_toy_dataset.py`. No real participant has been tested. They only show that the pipeline runs end to end and what the result tables will look like. Do not interpret them as findings: differences between form and sensor features, or between models, reflect how the generator was written.** Single run, no repeats, no confidence intervals. Reproduce with `python run_experiments.py --features form,sensors,both --splits people,time --imputers none,mean,ffill,linear --models naive,ridge,hgb`.

### Forecast error, split: Unseen person (MAE, lower is better; AUC for detecting low mood, higher is better)

| Model | form MAE | form AUC | sensors MAE | sensors AUC | both MAE | both AUC |
|---|---|---|---|---|---|---|
| Naive (last 7 days) | 0.267 | 0.90 | 0.267 | 0.90 | 0.267 | 0.90 |
| Ridge (linear imputation) | 0.281 | 0.94 | 0.295 | 0.91 | 0.339 | 0.91 |
| Gradient boosting (no imputation) | 0.313 | 0.90 | 0.355 | 0.87 | 0.351 | 0.87 |

### Forecast error, split: Future weeks (MAE, lower is better; AUC for detecting low mood, higher is better)

| Model | form MAE | form AUC | sensors MAE | sensors AUC | both MAE | both AUC |
|---|---|---|---|---|---|---|
| Naive (last 7 days) | 0.222 | 0.91 | 0.222 | 0.91 | 0.222 | 0.91 |
| Ridge (linear imputation) | 0.322 | 0.87 | 0.358 | 0.93 | 0.371 | 0.86 |
| Gradient boosting (no imputation) | 0.418 | 0.84 | 0.315 | 0.92 | 0.312 | 0.92 |

### Imputation error on hidden cells (standardized RMSE, lower is better)

| Imputer | both, Unseen person | both, Future weeks | form, Unseen person | form, Future weeks | sensors, Unseen person | sensors, Future weeks |
|---|---|---|---|---|---|---|
| ffill | 1.012 | 1.044 | 1.078 | 1.100 | 0.929 | 0.980 |
| linear | 0.889 | 0.918 | 0.956 | 0.983 | 0.800 | 0.842 |
| mean | 1.044 | 1.129 | 1.023 | 1.120 | 1.052 | 1.140 |

**What the table shows (toy data only):** the naive baseline has the lowest MAE in both splits, so the learned models do not beat it here; linear interpolation recovers hidden values better than forward-fill or the mean. SAITS, PatchTST and Chronos are not in these tables because they have not been run. Full per-imputer results are in `extensions/results/*.csv`.

---

## 10. Quick start

```bash
cd extensions
pip install -r requirements.txt
python tests/test_pipeline.py                                      # sanity checks
python run_experiments.py --features form,sensors,both             # fast, no PyTorch
python run_experiments.py --features form,both \
    --imputers none,mean,ffill,linear,saits \
    --models naive,ridge,hgb,patchtst,chronos                      # full grid
python run_experiments.py --data data/your_real_data.csv           # your own daily panel
```
Results go to `extensions/results/`. Add form items (eating out, exercise, alcohol, medication) by appending the column name to `FORM` in [`extensions/moodlab/data.py`](extensions/moodlab/data.py). Full plan and data format: [docs/extension_plan.md](docs/extension_plan.md).

## 11. Status

| Component | Status |
|---|---|
| Windowing, both splits, mean / ffill / linear imputers, naive, ridge, HGB, runner, tests | working, tested on toy data |
| SAITS, PatchTST, Chronos | written and syntax-checked, **not yet run** (need PyTorch, PyPOTS, Hugging Face access) |
| Real-data results, plots, Phase 3 methods | not started |

## 12. Repository layout

```
extensions/   moodlab/ (data, impute, models), run_experiments.py, scripts/, tests/, data/
docs/         extension_plan.md, original_project_readme.md
notebooks/ src/ figures/ outputs/   original upstream project, unchanged
```

## 13. References

- Du, W., Cote, D., Liu, Y. *SAITS: Self-Attention-based Imputation for Time Series.* 2023. [arXiv:2202.08516](https://arxiv.org/abs/2202.08516)
- Nie, Y. et al. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST).* ICLR 2023. [arXiv:2211.14730](https://arxiv.org/abs/2211.14730)
- Ansari, A. F. et al. *Chronos: Learning the Language of Time Series.* 2024. [arXiv:2403.07815](https://arxiv.org/abs/2403.07815)
- Das, A. et al. *A decoder-only foundation model for time-series forecasting (TimesFM).* 2024. [arXiv:2310.10688](https://arxiv.org/abs/2310.10688)

Architecture figures from the original papers are linked, not copied, to respect licenses; the diagrams above are our own simplified versions. This repository is MIT-licensed ([LICENSE](LICENSE)); base project by CharalamposGiannakis.
