"""IFT - Incremental Fine-Tuning."""

from __future__ import annotations

import multiprocessing

from ift import backend, dstruct, final_application, incremental, pretraining, setup, utils
from ift._cli import cli

__version__ = "0.1.0"

MAIN_PROCESS = multiprocessing.current_process().name == "MainProcess"


if MAIN_PROCESS:  # pragma: no cover
    from rdkit.Chem import rdDepictor

    # Visualization
    rdDepictor.SetPreferCoordGen(True)

__all__ = [
    "backend",
    "cli",
    "data_preparation",
    "dstruct",
    "final_application",
    "incremental",
    "pretraining",
    "setup",
    "utils",
]
