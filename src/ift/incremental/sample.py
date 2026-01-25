"""Functions for sampling molecules from fine-tuned models."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, TypeAlias

from ift._types import SamplingRun, StrPath, TrainName, TrainRun
from ift.backend.model import Model, load_model
from ift.backend.sample import SamplingEntry, get_entry, get_processed_smis
from ift.constants import HOLDOUT
from ift.incremental.data import stack_smis
from ift.incremental.log import SamplingLog, get_train_runs, read_sampled, save_sampled

if TYPE_CHECKING:
    from ift.backend.smis import StoredSmi
    from ift.external.lstm_clm.clm import VocabMultinomialCLM
    from ift.incremental.configuration import Configuration
    from ift.incremental.log import SamplingLog

logger = logging.getLogger(__package__)

TrainNames: TypeAlias = dict[SamplingRun, set[TrainName]]
"""Type alias for a dict of train names."""


def prepare(
    conf: Configuration, model_conf: Model, name: TrainName, weights: StrPath
) -> tuple[VocabMultinomialCLM, list[StoredSmi]]:
    """Prepares the model and data for sampling.

    Args:
        conf: The configuration.
        model_conf: Model configuration.
        name: The name of the training data.
        weights: The path to the weights file.

    Returns:
        A tuple containing the loaded CLM and stacked StoredSmi objects.
    """
    run = conf.run
    max_len = run.settings.model.max_len

    random = False  # sample doesnt use dropout
    clm = load_model(run.layers, max_len, random, weights, "skip", model_conf=model_conf)
    stacked_smis = stack_smis(name, conf.data)

    return clm, stacked_smis


def get_sampled_data(
    conf: Configuration,
    train_runs: Sequence[TrainRun],
    train_reps: int | Sequence[int],
    reps: int,
    sample_train_names: set[TrainName],
) -> tuple[dict[TrainRun, SamplingLog], dict[TrainRun, TrainNames]]:
    """Grab the data from the sampling log.

    Args:
        conf: Configuration.
        train_runs: The train runs to get the data from.
        train_reps: Number of training repetitions or sequence of indices.
        reps: Number of sampling repetitions.
        sample_train_names: Names of the training sets for sampling.

    Returns:
        A tuple with available sampled data (up to train reps/reps)
        and the missing train names.
    """
    sampled_data: dict[TrainRun, SamplingLog] = {}
    all_missing_names: dict[TrainRun, TrainNames] = {}

    if isinstance(train_reps, Sequence):
        train_reps = sorted(set(train_reps))
        train_runs = [train_runs[ix] for ix in train_reps]
    else:
        train_runs = train_runs[:train_reps]

    for tr in train_runs:
        all_missing_names[tr] = {}

        sampling_log = read_sampled(conf, tr)

        # Missing sampling replicates
        for sr_ix in range(reps):
            sr = SamplingRun(str(sr_ix))
            if sr in sampling_log:
                sampled_names = set(sampling_log[sr].keys())

                missing_names = sample_train_names - sampled_names

                if not missing_names:
                    logger.info("Skipping %s. repetition for train run %s", sr, tr)
                    continue

            else:
                sampling_log[sr] = {}
                missing_names = sample_train_names

            all_missing_names[tr][sr] = missing_names

        sampled_data[tr] = sampling_log

    return sampled_data, all_missing_names


def sample(
    conf: Configuration,
    model_conf: Model,
    name: TrainName,
    weights: StrPath,
    n_jobs: int,
    verbose: int = 0,
) -> SamplingEntry:
    """Samples data for a single train name.

    Args:
        conf: Configuration.
        model_conf: Model configuration.
        name: Name of the training data.
        weights: Path to the weights file.
        n_jobs: Number of parallel jobs to use.
        verbose: Verbosity level.

    Returns:
        A SamplingEntry object containing sampled data.
    """
    clm, stacked_smis = prepare(conf, model_conf, name, weights)

    ss_gen = get_processed_smis(clm, None, n_jobs, conf.run.augmentation != 0, verbose=verbose)
    return get_entry(ss_gen, conf.run.sample_size, stacked_smis)


def get_sample_train_names(
    conf: Configuration, sample_models: Literal["all", "train", "final", "holdout"]
) -> set[TrainName]:
    """Get the train names to sample from.

    Args:
        conf: The configuration.
        sample_models: Which models to sample from.
            If "all", sample from all train names.
            If "train" sample from all train names except the holdout.
            if "final" it uses the last not named holdout.
            if "holdout" it uses the holdout.

    Returns:
        The train names to sample from.

    Raises:
        ValueError: If the mode is unknown or there are no models to sample from.
    """
    train_names = conf.train_names
    # Get the train names to sample from
    if sample_models == "all":
        # take all models
        sample_train_names = set(train_names)
    elif sample_models == "train":
        sample_train_names = set(train_names) - {HOLDOUT}
    elif sample_models == "final":
        if len(train_names) < 2:  # noqa: PLR2004
            raise ValueError("Too few train names to sample from")
        sample_train_names = {train_names[-2]}
    elif sample_models == "holdout":
        sample_train_names = set(train_names) & {HOLDOUT}
    else:
        raise ValueError(f"Unknown sample_models mode: {sample_models}")

    if not sample_train_names:
        raise ValueError(f"No models to sample with {sample_models=} from {conf.train_names}")
    return sample_train_names


def sample_missing(
    conf: Configuration,
    model_conf: Model,
    reps: int,
    n_jobs: int,
    sample_models: Literal["all", "train", "final", "holdout"] = "final",
    train_reps: int | Sequence[int] | None = None,
    save_log: bool = True,
) -> dict[TrainRun, SamplingLog]:
    """Samples data from trained models.

    Args:
        conf: The configuration.
        model_conf: Model configuration.
        reps: The number of sampling repetitions.
        n_jobs: The number of parallel jobs to use for sampling.
        sample_models: Which models to sample from.
            If "all", sample from all train names.
            If "train" sample from all train names except the holdout.
            if "final" it uses the last not named holdout.
            if "holdout" it uses the holdout.
            Defaults to "final".
        train_reps: Which train repetitions to sample from.
            If None, it samples from all train repetitions.
            If an integer, it samples up to that number.
            If a sequence, it samples from those train repetitions.
        save_log: Whether to save the sampling log. Defaults to True.

    Returns:
        A dictionary with available sampled data.
    """
    # Get already trained runs
    train_runs = get_train_runs(conf, assert_trained=True)

    sample_train_names = get_sample_train_names(conf, sample_models)

    train_reps = train_reps or len(train_runs)

    # def grab_data
    sampled_data, missing_names = get_sampled_data(
        conf, train_runs, train_reps, reps, sample_train_names
    )

    for tr, tr_missing_names in missing_names.items():
        models_dir = conf.run_dir / "runs" / tr / "models"

        sampling_log = sampled_data[tr]

        for sr, sr_missing_names in tr_missing_names.items():
            logger.info("Sampling %s. repetition for train run %s", sr, tr)

            for missing_tn in sr_missing_names:
                weights = models_dir / f"{missing_tn}.h5"

                if not weights.exists():
                    logger.warning("Warning: Model %s does not exist", weights)
                    continue

                sampling_log[sr][missing_tn] = sample(conf, model_conf, missing_tn, weights, n_jobs)

        if save_log:
            save_sampled(conf, tr, sampling_log)

    return sampled_data
