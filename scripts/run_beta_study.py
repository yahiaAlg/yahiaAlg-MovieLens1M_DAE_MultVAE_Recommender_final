"""CLI: compare beta schedules for Mult-VAE on the validation split."""

import sys

from recsys.cli import run_training
from recsys.experiments import run_beta_study

if __name__ == "__main__":
    sys.exit(run_training("multvae", run_beta_study, __doc__))
