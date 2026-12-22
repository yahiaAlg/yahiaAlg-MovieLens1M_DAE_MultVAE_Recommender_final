"""CLI: train the denoising autoencoder."""

import sys

from recsys.cli import run_training
from recsys.training.trainer import train_dae

if __name__ == "__main__":
    sys.exit(run_training("dae", train_dae, __doc__))
