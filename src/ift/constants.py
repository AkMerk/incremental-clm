"""Global constants for the IFT package, including paths and naming."""

from __future__ import annotations

from ift._types import TrainName

DEFAULT_N_JOBS = 8
DEFAULT_REPS = 5
DEFAULT_SAMPLE_SIZE = 2048

# Train name constants
ALL = TrainName("all")
HOLDOUT = TrainName("holdout")
SCAFFOLDS = TrainName("scaffolds")
FULL = TrainName("full")
CHEMBL = TrainName("chembl")
