"""Type aliases used throughout the IFT project."""

from __future__ import annotations

import os
from typing import NewType, TypeAlias

import numpy as np
from numpy.typing import NDArray

StrPath: TypeAlias = str | os.PathLike[str]

BoolArray: TypeAlias = NDArray[np.bool_]
Int32Array: TypeAlias = NDArray[np.int32]
Float32Array: TypeAlias = NDArray[np.float32]

TrainName = NewType("TrainName", str)
TrainRun = NewType("TrainRun", str)
SamplingRun = NewType("SamplingRun", str)
