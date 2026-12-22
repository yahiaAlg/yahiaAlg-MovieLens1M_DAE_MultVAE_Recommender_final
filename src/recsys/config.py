"""Configuration loading."""

from pathlib import Path

import yaml

REQUIRED_SECTIONS = ("project", "data", "evaluation", "itemknn", "bpr_mf", "dae", "multvae", "outputs")


def load_config(path: str | Path) -> dict:
    """Read a YAML configuration file and check that every section exists."""
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    missing = [name for name in REQUIRED_SECTIONS if name not in (config or {})]
    if missing:
        raise ValueError(f"{path}: missing configuration sections {missing}")
    return config
