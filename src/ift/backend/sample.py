"""Sampling module for the IFT package."""

from __future__ import annotations

import math
from copy import copy
from typing import TYPE_CHECKING

from typing_extensions import override

from ift.backend.smis import GenSmi, StoredSmi, batch_process_smis
from ift.dstruct import PositiveInt, Struct
from ift.external.chem_tools import auto_parallel, mol_from_smi
from ift.external.chem_tools.randomized import randomize_many
from ift.utils import get_step_sizes, unpack_iterable

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import tensorflow as tf

    from ift._types import Float32Array
    from ift.external.lstm_clm.clm import VocabMultinomialCLM


class SamplingEntry(Struct):
    """Sampling entry for a train run."""

    sample_size: PositiveInt
    """Sample size"""
    invalids: list[GenSmi]
    """Invalid smis"""
    novos: list[GenSmi]
    """Novel smis"""
    not_novos: list[GenSmi]
    """Known smis."""

    @property
    def n_valid(self) -> int:
        """Number of valid smis."""
        return self.sample_size - sum(x.freq for x in self.invalids)

    @property
    def n_novo(self) -> int:
        """Number of novo smis."""
        return len(self.novos)

    @property
    def n_unique(self) -> int:
        """Number of unique smis."""
        not_novos = self.not_novos
        n_not_novos = len(not_novos) if not_novos else 0
        return self.n_novo + n_not_novos

    @override
    def __repr__(self) -> str:
        """Returns a string representation of the object."""
        return (
            f"{self.__class__.__name__}({self.sample_size=},"
            f" {self.n_valid=}, {self.n_unique=}, {self.n_novo=})"
        )


def adjust_scores(
    clm: VocabMultinomialCLM,
    poss_smis: Sequence[str],
    scores: tf.Tensor | None,
    n_jobs: int,
    n_repr: int = 10,
    verbose: int = 0,
) -> Float32Array:
    """Adjust the scores of the samples based on randomized perplexity.

    Args:
        clm: The CLM.
        poss_smis: A sequence of SMILES strings.
        scores: Optional tensor of initial scores for the SMILES.
        n_jobs: The number of parallel jobs to use for processing.
        n_repr: The number of times to randomize each SMILES string.
        verbose: Verbosity level.

    Returns:
        Adjusted scores for the input SMILES strings.

    Raises:
        ValueError: If `scores` is None and an invalid SMILES string is encountered.
    """
    from ift.external.lstm_clm.clm.randomized import RandomizedDataset

    # indices of valid samples and None for invalid samples
    poss_mols = auto_parallel(mol_from_smi, poss_smis, n_jobs)

    # select only the valids SMILES strings
    valids_plus_ix = [(ix, mol) for ix, mol in enumerate(poss_mols) if mol is not None]
    valid_ix = [ix for ix, _ in valids_plus_ix]
    valid_smis = [poss_smis[ix] for ix in valid_ix]

    if scores is None and len(valid_ix) != len(poss_smis):
        raise ValueError("Invalid SMILES strings are not allowed while `allow_invalid` is False.")

    # randomize the valids and calculate the perplexity
    valids_rd = RandomizedDataset(
        valid_smis, clm.vocab, randomize_many, n_jobs=n_jobs, verbose=verbose
    )
    valids_perps: Float32Array = valids_rd.randomized_perplexity(
        clm, n_repr=n_repr, n_jobs=n_jobs, verbose=verbose
    ).numpy()

    if scores is None:
        return valids_perps

    # set the perplexity of the valids to the mean of the perplexities
    scores_arr: Float32Array = scores.numpy()
    scores_arr[valid_ix] = valids_perps.mean(axis=1)

    return scores_arr


def generate_samples(
    clm: VocabMultinomialCLM,
    sample_size: int,
    random: bool,
    n_jobs: int,
    batch_size: int = 1024,
    verbose: int = 0,
) -> list[GenSmi]:
    """Generates samples and scores from the CLM.

    Args:
        clm: The CLM to generate samples from.
        sample_size: Number of samples to generate.
        random: If true, randomize the SMILES strings.
        n_jobs: Number of parallel jobs.
        batch_size: Batch size for generation.
        verbose: Verbosity level.

    Returns:
        A list of `GenSmi` objects,
        representing the generated samples with their scores.
    """
    vocab = clm.vocab

    n_batches = math.ceil(sample_size / batch_size)

    # generate the samples and perplexities
    samples, _, scores = clm.generate_with_perplexity(
        n_batches, batch_size=batch_size, verbose=verbose
    )

    # clip the samples and scores to the sample size
    samples, scores = samples[:sample_size], scores[:sample_size]

    # decode the samples to smiles
    smis = vocab.decode(samples)

    # create randomized perplexity if random training is enabled
    if random:
        scores_arr = adjust_scores(clm, smis, scores, n_jobs=n_jobs, verbose=verbose)
    else:
        scores_arr = scores.numpy()

    # store in `GenSmi` objects with freq=1
    return [
        GenSmi(smi=smi, score=score, freq=1) for smi, score in zip(smis, scores_arr, strict=True)
    ]


def get_processed_smis(
    clm: VocabMultinomialCLM,
    max_size: int | None,
    n_jobs: int,
    random: bool,
    step_size: int = 1024,
    verbose: int = 0,
) -> Iterator[GenSmi]:
    """Generates a step of preprocessed SMILES strings from a CLM.

    If the generator is exhausted, generates new samples
    until `max_size` is reached (or forever if `max_size` is None)

    Args:
        clm: The CLM to generate samples from.
        max_size: Maximum number of SMILES to generate. If None, generates forever.
        n_jobs: Number of parallel jobs to use.
        random: If true, randomize the generated SMILES strings.
        step_size: Number of SMILES to generate per step.
        verbose: Verbosity level.

    Yields:
        Scored and Processed GenSmi objects.
    """
    sizes = get_step_sizes(step_size, max_size)

    for sample_size in sizes:
        scored_smis = generate_samples(clm, sample_size, random, n_jobs=n_jobs)
        batch_process_smis(scored_smis, n_jobs=n_jobs, verbose=verbose)

        ss_gen = iter(scored_smis)

        yield from ss_gen


def get_entry(
    smis_it: Iterator[GenSmi],
    sample_size: int,
    stacked_smis: Sequence[StoredSmi],
    inplace: bool = False,
) -> SamplingEntry:
    """Generates a sampling entry by processing scored SMILES strings.

    Args:
        smis_it: Iterator of scored SMILES from `get_processed_smis`.
            Must have at least `sample_size` elements.
        sample_size: Number of samples to generate.
        stacked_smis: Stacked list of known SMILES strings.
        inplace: If true, the `GenSmi` objects in the iterator will be modified.
            Defaults to False.

    Returns:
        A SamplingEntry object containing sample information.
    """
    stacked_smis_set = {x.smi for x in stacked_smis}

    # get `sample_size` elements from the iterator
    scored_smis = unpack_iterable(smis_it, sample_size)

    # copy the objects to don't modify the original ones
    if not inplace:
        scored_smis = [copy(x.process()) for x in scored_smis]

    unique_dict: dict[str, GenSmi] = {}

    for ss in scored_smis:
        if ss.smi not in unique_dict:
            unique_dict[ss.smi] = ss
        else:
            known_elem = unique_dict[ss.smi]
            known_elem.score = min(ss.score, known_elem.score)
            known_elem.freq += ss.freq

    uniques = list(unique_dict.values())

    uniques_valids = [(x, x.is_valid) for x in uniques]

    invalids = [x for x, is_valid in uniques_valids if not is_valid]
    valids = [x for x, is_valid in uniques_valids if is_valid]

    valids_novos = [(x, x.smi not in stacked_smis_set) for x in valids]

    novos = [x for x, is_novo in valids_novos if is_novo]
    not_novos = [x for x, is_novo in valids_novos if not is_novo]

    return SamplingEntry(sample_size, invalids, novos, not_novos)


__all__ = [
    "SamplingEntry",
    "adjust_scores",
    "generate_samples",
    "get_entry",
    "get_entry",
    "get_processed_smis",
]
