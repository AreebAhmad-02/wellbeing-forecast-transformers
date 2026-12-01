"""Experiment 3: pretrained zero-shot forecasting (Chronos-Bolt).

Runs Chronos-Bolt on the imputed mood channel with no training, next to the naive and
ridge baselines. Needs `pip install torch chronos-forecasting` and internet access on
first use to download the weights.

    python experiments/03_pretrained_chronos.py [--features form,sensors,both] [--splits people,time]

Every flag of run_experiments.py is accepted and overrides the defaults below.
Results go to results/03_pretrained_chronos/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moodlab.runner import ROOT, main    # noqa: E402

if __name__ == "__main__":
    main(imputers="linear", models="naive,ridge,chronos", out=str(ROOT / "results" / "03_pretrained_chronos"))
