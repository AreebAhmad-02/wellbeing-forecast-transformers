"""Run the full experiment grid:  split x imputer x forecaster.

    python run_experiments.py                                   # fast, no PyTorch
    python run_experiments.py --imputers none,ffill,linear,saits                               --models naive,ridge,hgb,patchtst,chronos

Splits
  people  leave-people-out CV      -> works for someone the model never saw?
  time    same people, future weeks -> keeps working as time passes?

For one technique at a time see experiments/01_imputation.py,
02_transformer_forecast.py and 03_pretrained_chronos.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from moodlab.runner import main    # noqa: E402

if __name__ == "__main__":
    main()
