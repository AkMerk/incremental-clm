"""Base classes and utilities for molecular fingerprint generation."""

# ruff: noqa: SLF001
from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Generic, TypeVar

import numpy as np
from rdkit.Chem import DataStructs
from rdkit.Chem import rdFingerprintGenerator as rdFPGen
from typing_extensions import override

from ift.external.chem_tools._typing import UInt8Array
from ift.external.chem_tools.fingerprints.blockwise import blockwise_array

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from rdkit import Chem

    from ift.external.chem_tools._typing import Float32Array


T = TypeVar("T")


class FingerprintGenerator(Generic[T]):
    """Base class for fingerprint generators.

    Subclasses of this class should provide the abstract methods and a
    `name` and `_repr` attribute.

    Abstract Methods:
        get: Get the fingerprint of a molecule
        get_many: Get the fingerprints of multiple molecules
        similarity: Calculate the similarity between two fingerprints
        bulk_similarity: Calculate the similarity between
            a single and multiple fingerprints

    Methods:
        matrix_similarity: Calculate the similarity between
            two sequences of fingerprints
    """

    name: str
    """The public name of the fingerprint generator"""
    _repr: str
    """The representation of the fingerprint generator."""

    @override
    def __repr__(self) -> str:
        """Returns the string representation of the object."""
        return f"{self.__class__.__name__}({self._repr})"

    @abstractmethod
    def get(self, mol: Chem.Mol) -> T:
        """Gets the fingerprint of a molecule."""

    @abstractmethod
    def get_many(self, mols: Iterable[Chem.Mol], n_jobs: int = 1) -> Sequence[T]:
        """Gets the fingerprints of multiple molecules."""

    @classmethod
    @abstractmethod
    def similarity(cls, fp1: T, fp2: T) -> float:
        """Calculates the similarity between two fingerprints.

        For more sophisticated methods,
        consider using :module:`chem.similarity`.
        """

    @classmethod
    @abstractmethod
    def bulk_similarity(cls, fp1: T, fps: Sequence[T]) -> Sequence[float]:
        """Calculates the similarity between a single and multiple fingerprints."""

    @classmethod
    def matrix_similarity(
        cls, fps1: Sequence[T], fps2: Sequence[T], max_size: int = 1000, n_jobs: int = 1
    ) -> Float32Array:
        """Calculates the similarity between two sequences of fingerprints.

        Args:
            fps1: The first sequence of fingerprints.
            fps2: The second sequence of fingerprints.
            max_size: The maximum size of a batch for parallel processing.
            n_jobs: The number of parallel jobs to use.

        Returns:
            A Float32Array containing the similarity between
            the two sequences of fingerprints.
        """

        def _matrix_similarity(fps1: Sequence[T], fps2: Sequence[T]) -> Float32Array:
            return np.stack(
                [np.array(cls.bulk_similarity(fp1, fps2), dtype=np.float32) for fp1 in fps1]
            )

        return blockwise_array(
            fps1, fps2, _matrix_similarity, max_size=max_size, n_jobs=n_jobs
        ).astype(np.float32)


class GenericRDKitGenerator(FingerprintGenerator[DataStructs.ExplicitBitVect]):
    """Base class for RDKit fingerprint generators.

    Subclasses should provide the `_fpgen` attribute for a
        `rdFPGen.FingerprintGenerator64` object.
    """

    @override
    def get(self, mol: Chem.Mol) -> DataStructs.ExplicitBitVect:
        """Gets the fingerprint of a molecule."""
        return self._fpgen.GetFingerprint(mol)  # type: ignore[no-any-return]

    @override
    def get_many(
        self, mols: Iterable[Chem.Mol], n_jobs: int = 16
    ) -> tuple[DataStructs.ExplicitBitVect]:
        """Gets the fingerprints of multiple molecules."""
        mols = list(mols)
        return self._fpgen.GetFingerprints(mols, numThreads=n_jobs)

    @override
    @classmethod
    def similarity(
        cls, fp1: DataStructs.ExplicitBitVect, fp2: DataStructs.ExplicitBitVect
    ) -> float:
        """Calculates the Tanimoto similarity between two fingerprints."""
        return DataStructs.TanimotoSimilarity(fp1, fp2)

    @override
    @classmethod
    def bulk_similarity(
        cls, fp1: DataStructs.ExplicitBitVect, fps: Sequence[DataStructs.ExplicitBitVect]
    ) -> list[float]:
        """Calculates the Tanimoto similarity between one and multiple fingerprints."""
        return DataStructs.BulkTanimotoSimilarity(fp1, fps)

    if TYPE_CHECKING:
        """Internal type checking attributes"""

        @property
        def _fpgen(self) -> rdFPGen.FingerprintGenerator64: ...


class GenericRDKitNumpyGenerator(FingerprintGenerator[UInt8Array]):
    """Base class for RDKit fingerprint generators.

    Uses `FingerprintGenerator64.GetFingerprintAsNumPy`.

    Subclasses should provide the `_subgen` attribute, which should be a
        `GenericRDKitGenerator` subclass object.
    """

    @override
    def get(self, mol: Chem.Mol) -> UInt8Array:
        """Gets the fingerprint of a molecule as a numpy array."""
        fp = self._subgen._fpgen.GetFingerprintAsNumPy(mol)
        return fp.astype(np.uint8)  # type: ignore[no-any-return]

    @override
    def get_many(  # type: ignore[override]
        self, mols: Iterable[Chem.Mol], n_jobs: int = 16
    ) -> UInt8Array:
        """Gets the fingerprints of multiple molecules as a numpy array."""
        fps = self._subgen._fpgen.GetFingerprints(mols, numThreads=n_jobs)
        return np.stack([convert_bv_to_np(fp) for fp in fps])

    @override
    @classmethod
    def similarity(cls, fp1: UInt8Array, fp2: UInt8Array) -> float:
        """Calculates the Tanimoto similarity between two fingerprints."""
        num = np.sum(fp1 & fp2, axis=-1)
        den = np.sum(fp1 | fp2, axis=-1)
        return num / den  # type: ignore[no-any-return]

    @override
    @classmethod
    def bulk_similarity(  # type: ignore[override]
        cls, fp1: UInt8Array, fps: UInt8Array
    ) -> Float32Array:
        """Calculates the similarity between a fingerprint and multiple fingerprints."""
        return cls.similarity(fp1, fps)  # type: ignore[return-value]

    if TYPE_CHECKING:
        """Internal type checking attributes"""

        @property
        def _subgen(self) -> GenericRDKitGenerator: ...


def convert_bv_to_np(fp: DataStructs.ExplicitBitVect) -> UInt8Array:
    """Converts a `DataStructs.ExplicitBitVect` to a `np.ndarray`.

    Args:
        fp: Fingerprint to convert.

    Returns:
    Bit vector as a numpy array
    """
    fp_: bytes = DataStructs.BitVectToBinaryText(fp)
    return np.unpackbits(np.frombuffer(fp_, dtype=np.uint8), bitorder="little")


def convert_np_to_bv(fp: UInt8Array) -> DataStructs.ExplicitBitVect:
    """Converts a `np.ndarray` to a `DataStructs.ExplicitBitVect`.

    Args:
        fp: Fingerprint to convert.

    Returns:
        Bit vector as ExplicitBitVect.
    """
    new = DataStructs.ExplicitBitVect(len(fp))
    new.SetBitsFromList(fp.nonzero()[0].tolist())
    return new


__all__ = [
    "FingerprintGenerator",
    "GenericRDKitGenerator",
    "GenericRDKitNumpyGenerator",
    "convert_bv_to_np",
    "convert_np_to_bv",
]
