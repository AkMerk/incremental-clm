"""Functions for calculating internal similarity of fingerprints."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from rdkit import DataStructs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ift.external.chem_tools._typing import Float32Array


def _calc_internal_similarity(fps: Sequence[DataStructs.ExplicitBitVect]) -> list[list[float]]:
    """Calculates the internal similarity of a sequence of fingerprints.

    Args:
        fps: A sequence of RDKit fingerprints.

    Returns:
        A list of lists where each list contains the Tanimoto similarity
        of each fingerprint with all preceeding fingerprints.
    """

    def _calc_bulk_similarity(i: int) -> list[float]:
        """Calculates the similarity between the i-th fingerprint and the previous."""
        bulk_sim = DataStructs.BulkTanimotoSimilarity
        return bulk_sim(fps[i], fps[:i])

    return [_calc_bulk_similarity(i) for i in range(1, len(fps))]


def _lower_to_full_arr(lower: Sequence[Sequence[float]], fill: float = 0.0) -> Float32Array:
    """Converts a lower triangular matrix to a full matrix.

    Args:
        lower: A lower triangular matrix represented as a sequence of sequences.
        fill: The value to fill the diagonal with. Defaults to 0.0.

    Returns:
        A full matrix with lower triangular values filled from the input,
        with the diagonal set to the specified value and the upper triangle
        mirrored from the lower triangle.
    """
    n = len(lower) + 1
    full = np.empty((n, n), dtype=np.float32)
    full.fill(fill)
    for i in range(1, n):
        full[i, :i] = lower[i - 1]
        full[:i, i] = lower[i - 1]
    return full


def calc_internal_similarity(fps: Sequence[DataStructs.ExplicitBitVect]) -> list[float]:
    """Calculates the internal similarity of a sequence of fingerprints.

    Args:
        fps: A sequence of RDKit fingerprints.

    Returns:
        A flattened list of internal similarity values for the fingerprints.
    """
    data = _calc_internal_similarity(fps)

    return [s for d in data for s in d]


def calc_internal_similarity_matrix(
    fps: Sequence[DataStructs.ExplicitBitVect], fill: float = 0.0
) -> Float32Array:
    """Calculates the internal similarity of a sequence of fingerprints.

    Args:
        fps: A sequence of RDKit fingerprints.
        fill: The value to fill the diagonal with. Defaults to 0.0.

    Returns:
        A matrix of the similarity values of all provided fingerprints to each other
        with the diagonal set to the specified value.
    """
    data = _calc_internal_similarity(fps)
    return _lower_to_full_arr(data, fill)


__all__ = ["calc_internal_similarity", "calc_internal_similarity_matrix"]
