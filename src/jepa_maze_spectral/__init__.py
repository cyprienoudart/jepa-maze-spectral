"""Spectral persistent homology of a small JEPA world model's latent space."""

import os
from pathlib import Path

__version__ = "0.1.0"

DATA_ENV = "JEPA_MAZE_SPECTRAL_DATA"


def data_dir() -> Path:
    value = os.environ.get(DATA_ENV)
    if not value:
        raise RuntimeError(f"Set {DATA_ENV} to the directory of data, checkpoints and figures.")
    return Path(value).expanduser()
