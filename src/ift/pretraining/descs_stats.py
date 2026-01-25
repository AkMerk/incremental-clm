"""Functions for calculating molecular descriptors and KL divergences."""

from __future__ import annotations

import logging
from math import exp
from statistics import mean
from typing import TYPE_CHECKING, TypeVar

import numpy as np
from rdkit import Chem
from rdkit.ML.Descriptors import MoleculeDescriptors

from ift._types import Float32Array, Int32Array
from ift.external.chem_tools import auto_parallel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ift._types import Float32Array, Int32Array

logger = logging.getLogger(__package__)

CONTINUOUS_DESCRIPTORS = "BertzCT", "MolLogP", "MolWt", "TPSA"
DISCRETE_DESCRIPTORS = (
    "NumHAcceptors",
    "NumHDonors",
    "NumRotatableBonds",
    "NumAliphaticRings",
    "NumAromaticRings",
)

EPSILON = 1e-10
"""Constant for mathematical safety."""

NumberT = TypeVar("NumberT", np.float32, np.int32)


def continuous_kldiv(baseline: Float32Array, sampled: Float32Array) -> float:
    """Calculates the Kullback-Leibler divergence between two continuous distributions.

    Args:
        baseline: The baseline distribution.
        sampled: The sampled distribution.

    Returns:
        The KL divergence between the two distributions.
    """
    from scipy.stats import entropy, gaussian_kde

    p_kde = gaussian_kde(baseline)
    q_kde = gaussian_kde(sampled)
    x_eval = np.linspace(
        np.hstack([baseline, sampled]).min(), np.hstack([baseline, sampled]).max(), num=1000
    )
    p_dist = p_kde(x_eval) + EPSILON
    q_dist = q_kde(x_eval) + EPSILON

    return float(entropy(p_dist, q_dist))


def discrete_kldiv(baseline: Int32Array, sampled: Int32Array) -> float:
    """Calculates the Kullback-Leibler divergence between two discrete distributions.

    Args:
        baseline: The baseline distribution.
        sampled: The sampled distribution.

    Returns:
        The KL divergence between the two distributions.
    """
    from scipy.stats import entropy

    p_dist, bins = np.histogram(baseline, bins=10, density=True)
    p_dist += EPSILON
    q_dist, _ = np.histogram(sampled, bins=bins, density=True)
    q_dist += EPSILON

    return float(entropy(p_dist, q_dist))


def kl_div_score(*values: float) -> float:
    """Calculates an aggregate score from a list of KL divergences.

    Args:
        *values: The KL divergence values to aggregate.

    Returns:
        The mean of the exponential of the negative of the values.
    """
    return mean([exp(-v) for v in values])


def calc_desc_per_mol(
    mol: Chem.Mol, descriptors: Sequence[str], dtype: type[NumberT]
) -> NDArray[NumberT]:
    """Calculates descriptors for a molecule.

    Args:
        mol: Molecule
        descriptors: Descriptor names to calculate
        dtype: Data type, either np.float32 or np.int32

    Returns:
        Array of descriptors

    Raises:
        ValueError: If the descriptor calculation fails.
    """
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(  # type: ignore[no-untyped-call]
        descriptors
    )
    descs = calc.CalcDescriptors(mol)  # type: ignore[no-untyped-call]
    arr = np.array(descs, dtype=dtype)
    mask = np.isfinite(arr)
    if (mask == 0).sum() > 0:
        logger.warning(
            "Warning: %s contains an NAN physchem descriptor -> setting to 0", Chem.MolToSmiles(mol)
        )
        arr[~mask] = 0

    if arr is None:
        raise ValueError("Invalid descriptor")

    return arr


def _get_continuous_descriptors(mol: Chem.Mol) -> Float32Array:
    """Helper function to get continuous descriptors for a molecule."""
    return calc_desc_per_mol(mol, CONTINUOUS_DESCRIPTORS, np.float32)


def _get_discrete_descriptors(mol: Chem.Mol) -> Int32Array:
    """Helper function to get discrete descriptors for a molecule."""
    return calc_desc_per_mol(mol, DISCRETE_DESCRIPTORS, np.int32)


def get_descriptors(mols: Sequence[Chem.Mol], n_jobs: int) -> tuple[Float32Array, Int32Array]:
    """Calculates descriptors for a list of molecules.

    Args:
        mols: List of RDKit molecules.
        n_jobs: Number of parallel jobs to use.

    Returns:
        Tuple of continuous and discrete descriptors.
    """
    cont_desc_list = auto_parallel(
        _get_continuous_descriptors, mols, n_jobs, desc="Calculating descriptors (cont)"
    )
    cont_desc = np.vstack(cont_desc_list)
    disc_desc_list = auto_parallel(
        _get_discrete_descriptors, mols, n_jobs, desc="Calculating descriptors (disc)"
    )
    disc_desc = np.vstack(disc_desc_list)
    return cont_desc, disc_desc
