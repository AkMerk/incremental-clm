"""Functions for evaluating the rediscovery."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, TypeAlias, TypeVar

from ift._types import Float32Array, SamplingRun, StrPath, TrainName, TrainRun
from ift.backend.model import Model, load_model
from ift.backend.sample import adjust_scores
from ift.constants import HOLDOUT
from ift.dstruct import Struct
from ift.utils import get_multiple, set_multiple

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ift.backend.sample import SamplingEntry
    from ift.backend.smis import GenSmi, StoredSmi
    from ift.incremental.configuration import Configuration
    from ift.incremental.log import SamplingLog

logger = logging.getLogger(__package__)

T = TypeVar("T")

MAX_RANK_FOR_ADJUSTMENT = 600
"""The maximum rank for the perplexity adjustment."""


class FoundSmi(Struct):
    """A smis that has been rediscovered."""

    smi: str
    """The smis"""
    rank_by_perp: int
    """The rank by perplexity"""
    adj_rank_by_perp: int | None
    """The rank by perplexity adjusted for naive perplexity"""
    rank_by_freq: int
    """The rank by frequency"""
    perplexity: float
    """The perplexity"""
    activity: float
    """The activity"""
    freq: int
    """The frequency"""


class RediscoveryScore(Struct):
    """Rediscovery score for a sampling run."""

    holdout_size: int
    """The size of the holdout set"""
    rediscovered: list[FoundSmi]
    """The rediscovered smis"""
    freqs_by_perp: list[int]
    """The freqs in the order of perplexity ranks"""
    freqs_by_adj_perp: list[int] | None
    """The freqs by perplexity with exclusions for naive perplexity threshold"""
    freqs_by_freq: list[int]
    """The freqs in decreasing order"""


EvalScore: TypeAlias = dict[SamplingRun, RediscoveryScore]
"""Rediscovery scores for every sampling run."""

Evaluated: TypeAlias = dict[TrainRun, EvalScore]
"""Rediscovery scores for every train run and sampling run."""


def find_actives(
    holdout_set: Sequence[StoredSmi],
    ranked_smis: dict[str, tuple[int, int | None, int, GenSmi]],
    adjusted: bool,
) -> list[FoundSmi]:
    """Finds matches between the holdout set and the ranked SMILES strings.

    Args:
        holdout_set: The holdout set.
        ranked_smis: The ranked generated SMILES strings
            (by perplexity, adjusted for naive if available, and frequency).
        adjusted: Whether the perplexities are adjusted.

    Returns:
        The found SMILES strings as `FoundSmi` objects,
        sorted by the perplexity rank.
    """
    values_smis_list: list[FoundSmi] = []

    for known in holdout_set:
        found = ranked_smis.get(known.smi, None)

        # the holdout SMILES was not found
        if found is None:
            continue

        rank_by_perp, adj_rank_by_perp, rank_by_freq, generated = found

        if adj_rank_by_perp is not None and adj_rank_by_perp == -1:
            logger.warning("A holdout SMILES was filtered out: %s", known.smi)

        # if found, add to the lists
        values_smis = FoundSmi(
            smi=known.smi,
            rank_by_perp=rank_by_perp,
            adj_rank_by_perp=adj_rank_by_perp if adjusted else None,
            rank_by_freq=rank_by_freq,
            perplexity=generated.score,
            activity=known.score,
            freq=generated.freq,
        )

        values_smis_list.append(values_smis)

    # sort by score_rank
    return sorted(values_smis_list, key=lambda x: x.rank_by_perp)


def update_naive_perp(
    naive_perp: dict[str, float | None],
    smis: Sequence[str],
    layers: int,
    max_len: int,
    pretrained_model: StrPath,
    n_jobs: int,
    model_conf: Model,
) -> None:
    """Updates the naive perplexities on new SMILES strings.

    Args:
        naive_perp: Dictionary to store naive perplexity.
        smis: SMILES strings to calculate the perplexities for.
        layers: Number of LSTM layers.
        max_len: Maximum length of sequences.
        pretrained_model: Path to the naive model weights.
        n_jobs: Number of parallel jobs.
        model_conf: Model configuration.
    """
    # don't cache the naive perp keys as they might be updated
    # and used in another run of the same configuration
    missing = list(set(smis) - set(naive_perp))

    if not missing:
        return

    clm = load_model(layers, max_len, False, pretrained_model, "skip", model_conf=model_conf)

    perp_arr = adjust_scores(clm, missing, None, n_jobs)
    mean_perp: Float32Array = perp_arr.mean(axis=1)
    perp: list[float] = mean_perp.tolist()  # needed for json serialization

    new_perp_dict = dict(zip(missing, perp, strict=True))

    set_multiple(pretrained_model, new_perp_dict)
    naive_perp.update(new_perp_dict)
    logger.debug("Updated naive perplexities for %d SMILES strings", len(missing))


def last_index(sorted_data: Sequence[T], keys: Sequence[T]) -> int:
    """Gets the last index of the keys in the sorted data.

    Args:
        sorted_data: The sorted data.
        keys: The keys to search for.

    Returns:
        The last index of the specified keys in the data.
    """
    reversed_data = sorted_data[::-1]
    keys_set = set(keys)
    overlap = set(reversed_data) & keys_set
    if not overlap:
        return 0

    for ix, elem in enumerate(reversed_data):
        if elem in keys:
            return len(reversed_data) - ix

    raise AssertionError("This should never happen")


def _get_rediscovery_score(
    ranked_smis: dict[str, tuple[int, int | None, int, GenSmi]],
    score_sorted: Sequence[GenSmi],
    freq_sorted: Sequence[GenSmi],
    freqs_by_adj_perp: Sequence[int] | None,
    holdout_set: Sequence[StoredSmi],
    adjusted: bool,
    top_n: int,
) -> RediscoveryScore:
    """Builds a `RediscoveryScore` object."""
    rediscovered = find_actives(holdout_set, ranked_smis, adjusted)

    freqs_by_perp = [x.freq for x in score_sorted[:top_n]]

    freqs_by_freq = [x.freq for x in freq_sorted[:top_n]]

    return RediscoveryScore(
        holdout_size=len(holdout_set),
        rediscovered=rediscovered,
        freqs_by_perp=freqs_by_perp,
        freqs_by_adj_perp=list(freqs_by_adj_perp[:top_n]) if freqs_by_adj_perp else None,
        freqs_by_freq=freqs_by_freq,
    )


def get_rediscovery_score(
    top_n: int,
    entry: SamplingEntry,
    holdout_set: Sequence[StoredSmi],
    naive_perp_threshold: float | None,
    n_jobs: int,
    model_conf: Model,
    pretrained_model: StrPath | None = None,
    naive_perp: dict[str, float | None] | None = None,
    layers: int | None = None,
    max_len: int | None = None,
) -> RediscoveryScore:
    """Builds a `RediscoveryScore` object.

    Args:
        top_n: The n top-ranking molecules.
        entry: The SamplingEntry object containing the sampled data.
        holdout_set: A sequence of StoredSmi objects representing the holdout set.
        naive_perp_threshold: Threshold for the naive perplexity
            If None, no adjustment is done.
        n_jobs: The number of jobs to use for processing
        model_conf: Model configuration.
        pretrained_model: Weights for the naive model.
            Required if `naive_perp_threshold` is not None. Defaults to None.
        naive_perp: The naive perplexities.
            Required if `naive_perp_threshold` is not None. Defaults to None.
        layers: Number of layers of the model. Required if adjusting the perplexities.
        max_len: Maximum length of the used sequences.
            Required if adjusting the perplexities.

    Returns:
        A RediscoveryScore object.
    """
    # sort by score
    score_sorted = sorted(entry.novos)

    # sort by frequency
    freq_sorted = sorted(entry.novos, key=lambda x: x.freq, reverse=True)

    # frequency is not filtered as it is not affected by the low perplexity artefacts
    # but might be affected by extremely small molecules
    freq_ranks = {x.smi: rank for rank, x in enumerate(freq_sorted, start=1)}

    top_ranked = score_sorted[:MAX_RANK_FOR_ADJUSTMENT]

    # adjust the top 600
    # last_ix of holdout:
    last_ix = last_index(score_sorted, [x.smi for x in holdout_set])

    if last_ix > MAX_RANK_FOR_ADJUSTMENT:
        raise ValueError(f"Last index is greater than {MAX_RANK_FOR_ADJUSTMENT}")

    # start at 1 because of 1-indexing
    score_ranks = {x.smi: rank for rank, x in enumerate(top_ranked, start=1)}

    if naive_perp_threshold is None:
        # no adjustment
        ranked_smis: dict[str, tuple[int, int | None, int, GenSmi]] = {
            x.smi: (score_ranks[x.smi], None, freq_ranks[x.smi], x) for x in top_ranked
        }

        return _get_rediscovery_score(
            ranked_smis, score_sorted, freq_sorted, None, holdout_set, False, top_n
        )

    if layers is None or max_len is None or pretrained_model is None or naive_perp is None:
        raise ValueError("Some arguments are none")

    update_naive_perp(
        naive_perp,
        [x.smi for x in top_ranked],
        layers,
        max_len,
        pretrained_model,
        n_jobs,
        model_conf,
    )

    # called after the update
    naive_adjusted_scores = [
        elem
        for elem in top_ranked
        if (naive_perp[elem.smi] or float("nan")) >= naive_perp_threshold
    ]

    adjusted_ranks = {x.smi: rank for rank, x in enumerate(naive_adjusted_scores, start=1)}

    # -1 for filtered ones
    ranked_smis = {
        x.smi: (score_ranks[x.smi], adjusted_ranks.get(x.smi, -1), freq_ranks[x.smi], x)
        for x in top_ranked
    }

    logger.debug("Removed by naive perplexity: %d", len(top_ranked) - len(naive_adjusted_scores))
    # if their would be any matches higher than this index, it would raise above

    return _get_rediscovery_score(
        ranked_smis,
        score_sorted,
        freq_sorted,
        [x.freq for x in naive_adjusted_scores],
        holdout_set,
        True,
        top_n,
    )


def eval_holdout(
    top_n: int,
    sampling_data: dict[SamplingRun, SamplingEntry],
    holdout_set: Sequence[StoredSmi],
    naive_perp_threshold: float | None,
    n_jobs: int,
    model_conf: Model,
    pretrained_model: StrPath | None = None,
    naive_perp: dict[str, float | None] | None = None,
    layers: int | None = None,
    max_len: int | None = None,
) -> EvalScore:
    """Evaluate the scores for a single train_name.

    Builds the comparison set and searches the sampled SMILES strings for matches.

    Args:
        top_n: The n top-ranking molecules.
        sampling_data: Sampling data for different runs.
        holdout_set: The holdout data to check for.
        naive_perp_threshold: Threshold for naive perplexity.
            If None, no adjustment is done.
        n_jobs: Number of jobs for parallel processing.
        model_conf: Model configuration.
        pretrained_model: Path to the naive model.
            Required if naive perplexity threshold is set.
        naive_perp: Dictionary of naive perplexity values.
            Required if naive perplexity threshold is set.
        layers: The layers of the model.
            Required if naive perplexity threshold is set.
        max_len: Maximum length of the sequences.
            Required if naive perplexity threshold is set.

    Returns:
        The RediscoveryScore for each sampling run in a dictionary.
    """
    scores: EvalScore = {}

    for sampling_run, entry in sampling_data.items():
        logger.debug("Evaluating sampling run %s", sampling_run)
        r_score = get_rediscovery_score(
            top_n,
            entry,
            holdout_set,
            naive_perp_threshold,
            n_jobs,
            model_conf,
            pretrained_model,
            naive_perp,
            layers,
            max_len,
        )

        scores[sampling_run] = r_score

    return scores


def eval_sampling_data(
    top_n: int,
    sampling_data: dict[TrainRun, dict[SamplingRun, SamplingEntry]],
    holdout_set: Sequence[StoredSmi],
    naive_perp_threshold: float | None,
    n_jobs: int,
    model_conf: Model,
    pretrained_model: StrPath | None = None,
    naive_perp: dict[str, float | None] | None = None,
    layers: int | None = None,
    max_len: int | None = None,
) -> Evaluated:
    """Evaluates the sampling data for the final training step.

    Args:
        top_n: The n top-ranking molecules.
        sampling_data: The sampling data to evaluate.
        holdout_set: A sequence of StoredSmi objects representing the holdout set.
        naive_perp_threshold: The threshold for the naive perplexities.
            If None, it is not adjusted.
        n_jobs: The number of jobs to run in parallel.
        model_conf: Model configuration.
        pretrained_model: Weights for the naive model.
            Required if `naive_perp_threshold` is not None. Defaults to None.
        naive_perp: The naive perplexities (modified in place).
            Required if `naive_perp_threshold` is not None. Defaults to None.
        layers: Number of layers in the model. Required if using naive perplexities.
        max_len: Max length of a sequence in the model.
            Required if using naive perplexities.

    Returns:
        A dictionary of `EvalScore` objects.

    Raises:
        ValueError: If the `pretrained_model` is None but a threshold was given.
        ValueError: If the `naive_perp_db` is None but a threshold was given.
        ValueError: If the `naive_perp` is None but a threshold was given.
        ValueError: If the number of layers or max length is None
             but a threshold was given.
    """
    scores: Evaluated = {}

    for train_run, train_run_data in sampling_data.items():
        logger.debug("Evaluating train run %s", train_run)
        scores[train_run] = eval_holdout(
            top_n,
            train_run_data,
            holdout_set,
            naive_perp_threshold,
            n_jobs,
            model_conf,
            pretrained_model,
            naive_perp,
            layers,
            max_len,
        )

    return scores


def eval_final(
    conf: Configuration,
    sampling_data: dict[TrainRun, SamplingLog],
    final_name: TrainName,
    pretrained_model: StrPath | None,
    naive_perp_threshold: float | None,
    n_jobs: int,
    model_conf: Model,
) -> Evaluated:
    """Evaluates the configuration.

    Args:
        conf: The configuration.
        sampling_data: The sampling data.
        final_name: The final training name.
        pretrained_model: Weights for the naive model.
            Required if `naive_perp_threshold` is not None.
        naive_perp_threshold: The threshold for the naive perplexities.
            If None, it is not adjusted.
        n_jobs: The number of jobs to run in parallel.
        model_conf: Model configuration.

    Returns:
        The evaluation data

    Raises:
        ValueError: If the  naive model or perp db or naive perplexity is missing
             while a threshold was given.
    """
    run = conf.run
    top_n = run.settings.data.top_n

    # read all sampled files from the runs directory
    selected_data: dict[TrainRun, dict[SamplingRun, SamplingEntry]] = {}

    for tr, tr_data in sampling_data.items():
        selected_data[tr] = {sr: sr_data[final_name] for sr, sr_data in tr_data.items()}

    if not selected_data:
        raise ValueError("No data to evaluate")

    logger.info("Evaluating %s", conf.run_dir)

    holdout_set = conf.data[HOLDOUT]

    if naive_perp_threshold is None:
        if pretrained_model is not None:
            logger.warning("Naive model and perplexities are not used, as the threshold is None")
        return eval_sampling_data(top_n, selected_data, holdout_set, None, n_jobs, model_conf)

    if pretrained_model is None:
        raise ValueError("Naive model is required for adjusting perplexities")

    all_novos = {
        x.smi
        for sr_data in selected_data.values()
        for entry in sr_data.values()
        for x in entry.novos
    }
    # make the dict smaller by using only the needed keys

    # update the dict with the new perplexities
    cached_perp = get_multiple(pretrained_model, all_novos)

    logger.debug("Loaded %d naive perplexities from cache", len(cached_perp))

    return eval_sampling_data(
        top_n,
        selected_data,
        holdout_set,
        naive_perp_threshold,
        n_jobs,
        model_conf,
        pretrained_model,
        cached_perp,
        run.layers,
        run.settings.model.max_len,
    )
