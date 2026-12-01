"""Experiment 2: transformer forecasting (PatchTST-style).

Trains the small PatchTST on linearly imputed windows and compares it with the naive,
ridge and gradient boosting baselines. Needs `pip install torch`.

    python experiments/02_transformer_forecast.py [--features form,sensors,both] [--splits people,time]

Every flag of run_experiments.py is accepted and overrides the defaults below.
Results go to results/02_transformer_forecast/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moodlab.runner import ROOT, main    # noqa: E402

if __name__ == "__main__":
    main(imputers="linear", models="naive,ridge,hgb,patchtst", out=str(ROOT / "results" / "02_transformer_forecast"))
