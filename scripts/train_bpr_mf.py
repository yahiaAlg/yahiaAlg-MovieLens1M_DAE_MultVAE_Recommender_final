"""CLI: train the BPR-MF baseline."""

import sys

from recsys.cli import run_training
from recsys.training.trainer import train_bpr_mf

if __name__ == "__main__":
    sys.exit(run_training("bpr_mf", train_bpr_mf, __doc__))
