"""CLI: train Mult-VAE with the configured beta schedule."""

import sys

from recsys.cli import run_training
from recsys.training.trainer import train_multvae

if __name__ == "__main__":
    sys.exit(run_training("multvae", train_multvae, __doc__))
