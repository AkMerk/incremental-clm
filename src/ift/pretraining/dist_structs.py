"""Data structures for comparison and evaluation of generated molecules."""

from __future__ import annotations

from typing import Literal, NamedTuple, TypeAlias

from rdkit import Chem  # noqa: TC002
from rdkit.DataStructs import ExplicitBitVect  # noqa: TC002

from ift._types import Float32Array, Int32Array  # noqa: TC001
from ift.dstruct import Struct

ExclKey: TypeAlias = tuple[Literal["excl"], str]
"""Key for a holdout-removed chembl set."""


class SampleInfo(NamedTuple):
    """Information about the samples."""

    validity: float
    """Validity of the samples."""
    uniqueness: float
    """Uniqueness of the samples."""
    novelty: float
    """Novelty of the samples."""


class SubDistribution(Struct):
    """The important subset of the distribution data."""

    key: str | ExclKey
    """The key of the sub-comparison."""
    kl_divs: dict[str, float]
    """The KL divergences."""
    int_sim: float
    """The internal similarity."""
    fcd_score: float
    """The FCD score."""
    size: int
    """The size of the data."""


class DistributionData(Struct):
    """The data for the distribution of a model."""

    key: str | ExclKey
    """The key of the data."""
    cans: list[str]
    """The canonical SMILES."""
    mols: list[Chem.Mol]
    """The RDKit molecules."""
    validity: float
    """The validity score."""
    uniqueness: float
    """The uniqueness score."""
    novelty: float
    """The novelty score."""
    fps: list[ExplicitBitVect]
    """The Morgan fingerprints."""
    cont_desc: Float32Array
    """The continuous descriptors. float32[sample_size, 4]"""
    disc_desc: Int32Array
    """The discrete descriptors. int32[sample_size, 5]."""
    sim_max: Float32Array
    """The maximum similarity. float32[sample_size]"""
    mu: Float32Array
    """The mean of the FCD scores. float32[512]"""
    sigma: Float32Array
    """The standard deviation of the FCD scores. float32[512, 512]"""
    qed_scores: list[float]
    """The QED scores."""
    sa_scores: list[float]
    """The SA scores."""
    npains: list[Chem.Mol]
    """The NPAINS molecules."""
    npains_score: float
    """The NPAINS score."""
    sub: SubDistribution | None = None
    """The subset."""

    @property
    def size(self) -> int:
        """The size of the data."""
        return len(self.cans)


class Epoch(Struct):
    """The data for a single epoch."""

    epoch: int
    """The epoch number."""
    validity: float
    """The validity score."""
    uniqueness: float
    """The uniqueness score."""
    novelty: float
    """The novelty score."""
    qed_score: float
    """The QED score."""
    sa_score: float
    """The SA score."""
    npains_score: float
    """The NPAINS score."""
    desc_score: float
    """The descriptor score."""
    fcd_score: float
    """The FCD score."""
