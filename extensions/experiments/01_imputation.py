"""Experiment 1: missing-data handling.

Compares none / mean / ffill / linear / SAITS two ways: by hiding 15% of known cells
and scoring recovery, and by the forecast error of naive, ridge and gradient boosting
after each imputer. SAITS needs `pip install torch pypots`.

    python experiments/01_imputation.py [--features form,sensors,both] [--splits people,time]

Every flag of run_experiments.py is accepted and overrides the defaults below.
Results go to results/01_imputation/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moodlab.runner import ROOT, main    # noqa: E402

if __name__ == "__main__":
    main(imputers="none,mean,ffill,linear,saits", models="naive,ridge,hgb", out=str(ROOT / "results" / "01_imputation"))
