"""Classes for storing SMILES strings and their associated data.

Usage:
    >>> # Store a SMILES string with a activity value
    >>> train_smi = StoredSmi(smi="CCO", score=1.0)
    >>> train_smi.process()
    >>> train_smi
    StoredSmi(CCO, 1, processed)
    >>> train_smi.mol, train_smi.is_processed
    (<rdkit.Chem.rdchem.Mol object at 0x7f6d6c3f6e40>, True)
    >>> # Store a SMILES string with e.g perplexity and frequency
    >>> gen_smi = GenSmi(smi="CCO", score=1.0, freq=10)
    >>> gen_smi
    GenSmi(CCO, 1, 10)
"""

from __future__ import annotations

import logging
from collections.abc import MutableSequence, Sequence
from typing import ClassVar, NamedTuple, TypeVar

import numpy as np
from rdkit import Chem  # noqa: TC002
from typing_extensions import Self, override

from ift.dstruct import Struct
from ift.external.chem_tools import auto_parallel, get_processed_smi
from ift.external.chem_tools.randomized import augment_smis_plus

logger = logging.getLogger(__package__)


class SmiEntry(NamedTuple):
    """Simpler representation of a SMILES string for json serialization."""

    smi: str
    """The SMILES string."""
    is_valid: bool
    """If the SMILES is valid."""
    score: float | None
    """The perplexity, sometime None on failure."""
    freq: int
    """The frequency."""


class SMILES(Struct, omit_defaults=True):
    """A stored SMILES string.

    It can be processed to add the corresponding RDKit molecule.
    It will be sorted by the `score` attribute.
    """

    SCORE_ALLOWED: ClassVar[bool] = False
    """Whether the score is allowed. Defaults to False."""

    FREQ_ALLOWED: ClassVar[bool] = False
    """Whether the frequency is allowed. Defaults to False."""

    smi: str
    """The SMILES string."""
    score: float | None = None
    """The score (either affinity or perplexity)."""
    freq: int | None = None
    """The frequency."""
    mol: Chem.Mol | None = None
    """The molecule (None if unprocessed or invalid). Defaults to None."""
    is_processed: bool = False
    """The state of the molecule processing."""

    def __post_init__(self) -> None:
        """Validates the provided parameters."""
        if not self.SCORE_ALLOWED ^ (self.score is None):
            raise ValueError("Score must be set if allowed and vice versa")
        if self.freq is not None and not self.FREQ_ALLOWED:
            raise ValueError("SMILES does not support freq")
        if isinstance(self.is_processed, int):
            self.is_processed = bool(self.is_processed)

    @property
    def data(self) -> tuple[float, ...]:
        """Data for hashing and equality."""
        return ()

    @override
    def __hash__(self) -> int:
        """Computes the hash of the object."""
        # multiply by 2 (as hash(-1) == hash(-2))
        multiplied_data = (x * 2 for x in self.data)
        return hash((*multiplied_data, self.smi))

    @override
    def __eq__(self, o: object) -> bool:
        """Compares equality with other object."""
        if type(o) is not self.__class__:  # pylint: disable=unidiomatic-typecheck
            raise TypeError(f"Cannot compare {type(self)} and {type(o)}")
        return hash(self) == hash(o)

    def __lt__(self, o: object) -> bool:
        """Compares less than with other object."""
        if type(o) is not self.__class__:  # pylint: disable=unidiomatic-typecheck
            raise TypeError(f"Cannot compare {type(self)} and {type(o)}")
        return (*self.data, self.smi) < (*o.data, o.smi)

    @override
    def __repr__(self) -> str:
        """Returns a string representation of the object."""
        proc_suffix = ", processed" if self.is_processed else ""

        def _format(x: float | int) -> str:  # noqa: PYI041
            """Returns absolute stringified version (also integer if possible)."""
            x = abs(x)
            if not isinstance(x, int) and x.is_integer():
                return str(int(x))
            return str(x)

        formatted_data = (_format(x) for x in self.data)
        hash_str = ", ".join((self.smi, *formatted_data))

        return f"{self.__class__.__name__}({hash_str}{proc_suffix})"

    @property
    def vmol(self) -> Chem.Mol:
        """RDKit molecule of the stored SMILES string.

        Raises:
            ValueError: If the molecule could not be processed.
        """
        self.process()
        if not self.mol:
            raise ValueError("SMILES could not be processed.")
        return self.mol

    def process(self) -> Self:
        """Process the SMILES string. Adding the molecule to the object.

        Example:
            >>> smi = StoredSmi(smi="CCO", score=1.0)
            >>> smi.mol, smi.is_processed
            (None, False)
            >>> smi.process()
            >>> smi.mol, smi.is_processed
            (<rdkit.Chem.rdchem.Mol object at 0x7f6d6c3f6e40>, True)

        Returns:
            Self as processed and mutated object.
        """
        batch_process_smis(self, n_jobs=1)
        return self

    @property
    def is_valid(self) -> bool:
        """Whether the SMILES string is valid.

        If the model is not processed, it is processed and mutated on access.
        """
        return self.process().mol is not None


SmilesT = TypeVar("SmilesT", bound=SMILES)


class StoredSmi(SMILES):
    """A stored SMILES string with a score (e.g. affinity)."""

    smi: str
    """The SMILES string"""
    score: float
    """The affinity."""

    SCORE_ALLOWED: ClassVar[bool] = True
    """A score has to be provided."""

    @property
    def label(self) -> str:
        """Label in plots (smi (score))."""
        return f"{self.smi} ({self.score:.2f})"

    @override
    @property
    def data(self) -> tuple[float, ...]:
        """Returns the data for hashing and comparison."""
        return (self.score,)


class GenSmi(StoredSmi):
    """A generated SMILES string, extending `StoredSmi` with a frequency attribute."""

    FREQ_ALLOWED: ClassVar[bool] = True
    """Frequency has to be provided."""

    smi: str
    """The SMILES string"""
    score: float
    """The perplexity"""
    freq: int
    """The frequency"""

    @override
    @property
    def data(self) -> tuple[float, ...]:
        """Returns the data for hashing and comparison."""
        freq = float(self.freq)
        return (self.score, -freq)

    @override
    @property
    def label(self) -> str:
        """Label in plots (smi (perp, freq))."""
        perp = 1000 * (self.score - 1.0)
        return f"{self.smi} ({perp:.3f}, {self.freq})"


def batch_process_smis(
    smis: SmilesT | MutableSequence[SmilesT], n_jobs: int, verbose: int = 0
) -> None:
    """Process a single or multiple `SMILES` objects.

    If a sequence of SMILES objects is provided,
    the objects are processed in parallel.

    As they are mutable, the results are stored in the objects themselves.
    Only unprocessed objects are processed.

    Example:
        >>> smis = [StoredSmi(smi="CCO", score=1.0)]
        >>> smis[0].mol, smis[0].is_processed
        (None, False)
        >>> batch_process_smis(smis, n_jobs=2)
        >>> smis[0].mol, smis[0].is_processed
        (<rdkit.Chem.rdchem.Mol object at 0x7f6d6c3f6e40>, True)

    Args:
        smis: A single or multiple SMILES objects.
        n_jobs: The number of jobs.
        verbose: The verbosity level. Defaults to 0.
    """

    def _apply_result(smi: SmilesT, process_result: tuple[str, Chem.Mol] | None) -> None:
        """Mutate stored smi object with the result of processing."""
        smi.is_processed = True
        if process_result is None:
            return
        smi.smi, smi.mol = process_result

    # If a single object is provided, process it and return
    if not isinstance(smis, MutableSequence):
        if smis.is_processed:
            return
        process_result = get_processed_smi(smis.smi, assert_valid=False)
        _apply_result(smis, process_result)
        return

    # if multiple objects are provided, process them in parallel
    # only process unprocessed smis
    unprocessed = [(ix, x) for ix, x in enumerate(smis) if not x.is_processed]

    it = ((x.smi, False, True) for _, x in unprocessed)

    process_results = auto_parallel(
        get_processed_smi,
        it,
        n_jobs=n_jobs,
        desc="Processing smis",
        verbose=verbose,
        total=len(unprocessed),
    )

    for g, process_result in zip(smis, process_results, strict=True):
        _apply_result(g, process_result)


def augment_stored_smis(
    smis: Sequence[StoredSmi], augmentation: int, n_jobs: int, verbose: int = 0
) -> list[StoredSmi]:
    """Augment the given stored SMILES strings, keeping the scores.

    Example:
        >>> smis = [StoredSmi(smi="CCO", score=1.0)]
        >>> augment_stored_smis(smis, 2)
        [StoredSmi(smi="CCO", score=1.0), StoredSmi(smi="OCC", score=1.0)]

    Args:
        smis: Data to augment.
        augmentation: Number of augmentations.
        n_jobs: Number of jobs.
        verbose: Verbosity level. Defaults to 0.

    Returns:
        Augmented data.
    """
    scores = np.array([x.score for x in smis], dtype=np.float32)
    rnd_smis, *additional_scores = augment_smis_plus(
        [x.smi for x in smis], scores, n_repr=augmentation, n_jobs=n_jobs, verbose=verbose
    )
    return [
        StoredSmi(smi=smi, score=score)
        for smi, score in zip(rnd_smis, additional_scores[0], strict=True)
    ]


__all__ = ["SMILES", "GenSmi", "SmiEntry", "StoredSmi", "augment_stored_smis", "batch_process_smis"]
