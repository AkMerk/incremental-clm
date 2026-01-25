"""Frechet ChemNet Distance (FCD)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import nn

    from ift.external.chem_tools._typing import Float32Array


def calc_fcd_stats(
    smiles: Sequence[str], model: nn.Sequential | None = None
) -> tuple[Float32Array, Float32Array]:
    """Calculates the mean and covariance of the Frechet ChemNet Distance (FCD).

    Args:
        smiles: A sequence of SMILES strings.
        model: A model to use for calculating the FCD. If None, a default model is used.

    Returns:
        A tuple containing the mean and covariance matrix of the FCD embeddings.
    """
    import fcd

    if model is None:
        model = fcd.load_ref_model(str(Path(fcd.__file__).parent / "ChemNet_v0.13_pretrained.pt"))

    act = fcd.get_predictions(model, smiles)

    mu: Float32Array = np.mean(act, axis=0)
    sigma: Float32Array = np.cov(act.T)

    return mu, sigma


__all__ = ["calc_fcd_stats"]
