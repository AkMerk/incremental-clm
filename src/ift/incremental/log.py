"""Functions for logging sampling results."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, TypeAlias

import msgspec

from ift._types import SamplingRun, StrPath, TrainName, TrainRun
from ift.backend.sample import SamplingEntry
from ift.backend.smis import GenSmi, SmiEntry, StoredSmi
from ift.external.simple_io import read_structured, write_structured
from ift.incremental.data import stack_smis

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from ift.incremental.configuration import Configuration
    from ift.incremental.evaluate import Evaluated

logger = logging.getLogger(__package__)


def sampling_log_from_json(
    json_data: dict[str, Any] | SmiJsonDump, train_data: Mapping[TrainName, Sequence[StoredSmi]]
) -> SamplingLog:
    """Converts a nested dictionary to a SamplingLog object.

    Args:
        json_data: The JSON data as a nested dictionary.
        train_data: The train data mapped to train names.

    Returns:
        A SamplingLog object.
    """
    stacked_smis: dict[TrainName, list[StoredSmi]] = {}

    def _validate(
        json_data: dict[str, Any] | SmiJsonDump,
    ) -> dict[SamplingRun, dict[TrainName, list[SmiEntry]]]:
        """Validates the JSON data."""
        return msgspec.convert(json_data, SmiJsonDump)

    def _load(elems: list[SmiEntry], tn: TrainName) -> SamplingEntry:
        """Load a list of SmiEntry to a SamplingEntry."""
        valids: list[GenSmi] = []
        invalids: list[GenSmi] = []
        for elem in elems:
            gen_smi = GenSmi(elem.smi, elem.score or float("nan"), elem.freq)
            if elem.is_valid:
                valids.append(gen_smi)
            else:
                invalids.append(gen_smi)
        sample_size = sum(x.freq for x in valids + invalids)

        if tn not in stacked_smis:
            stacked_smis[tn] = stack_smis(tn, train_data)

        stacked_set = {x.smi for x in stacked_smis[tn]}
        novos = [x for x in valids if x.smi not in stacked_set]
        not_novos = [x for x in valids if x.smi in stacked_set]
        return SamplingEntry(sample_size, invalids, novos, not_novos)

    json_data = _validate(json_data)

    return {
        sampling_run: {
            train_name: _load(entry_data, train_name)
            for train_name, entry_data in sampling_data.items()
        }
        for sampling_run, sampling_data in json_data.items()
    }


def sampling_log_to_json(data: SamplingLog) -> SmiJsonDump:
    """Recursively converts a SamplingLog object to a nested dictionary.

    Args:
        data: The SamplingLog object to convert.

    Returns:
        A nested dictionary representing the SamplingLog object.
    """

    def _zipped_smis(entry: SamplingEntry) -> Iterator[tuple[bool, GenSmi]]:
        """Zip valid flags and `GenSmi`."""
        validity_flags = [False] * len(entry.invalids) + [True] * (
            len(entry.novos) + len(entry.not_novos)
        )
        return zip(validity_flags, entry.invalids + entry.novos + entry.not_novos, strict=True)

    return {
        sampling_run: {
            train_name: [
                SmiEntry(x.smi, is_valid, float(x.score), int(x.freq))
                for is_valid, x in _zipped_smis(entry)
            ]
            for train_name, entry in sampling_data.items()
        }
        for sampling_run, sampling_data in data.items()
    }


def read_evaluated(evaluated_path: StrPath) -> Evaluated:
    """Reads the evaluation data from the run directory.

    Args:
        evaluated_path: The path to the evaluation data.

    Returns:
        The evaluation data.
    """
    from ift.incremental.evaluate import Evaluated  # circular import

    return read_structured(evaluated_path, Evaluated)


def save_evaluated(evaluated_path: StrPath, evaluated: Evaluated) -> None:
    """Writes the evaluation data to the run directory.

    Args:
        evaluated_path: The path to the evaluation data.
        evaluated: The evaluation data.
    """
    write_structured(evaluated_path, evaluated, indent=2)


def read_sampled(conf: Configuration, train_run: TrainRun, allow_empty: bool = True) -> SamplingLog:
    """Reads the sampling log from the run directory.

    Args:
        conf: The configuration.
        train_run: The training run.
        allow_empty: Whether to allow empty sampling logs. Defaults to True.

    Returns:
         The sampling log.

    Raises:
        RuntimeError: If an error occurs while reading the file.
        FileNotFoundError: If no file is found and `allow_empty` is False.
    """
    sampled_path = conf.run_dir / "runs" / train_run / "sampled.json"

    try:
        data = read_structured(sampled_path, SmiJsonDump)
        return sampling_log_from_json(data, conf.data)
    except RuntimeError:
        logger.exception("Error reading %s", sampled_path)
        raise
    except FileNotFoundError:
        if not allow_empty:
            raise

        return {}


def save_sampled(conf: Configuration, train_run: TrainRun, sampled: SamplingLog) -> None:
    """Writes the sampling log for the current training run.

    Args:
        conf: The configuration.
        train_run: The training run.
        sampled: The sampling log.
    """
    sampled_path = conf.run_dir / "runs" / train_run / "sampled.json"
    data = sampling_log_to_json(sampled)
    write_structured(sampled_path, data)


def read_all_sampled(conf: Configuration) -> dict[TrainRun, SamplingLog]:
    """Reads the sampling data from the run directory.

    Args:
        conf: The configuration.

    Returns:
        The sampling data

    Raises:
        ValueError: If no samples are found for a train run
    """
    run_datas = {tr: read_sampled(conf, tr) for tr in get_train_runs(conf)}

    if not all(run_datas.values()):
        data_lens = {k: len(v) for k, v in run_datas.items()}
        raise ValueError(f"Not all runs have samples for {conf.run_dir}: {data_lens}")

    return run_datas


def get_train_runs(conf: Configuration, assert_trained: bool = True) -> list[TrainRun]:
    """Returns a list of the training run indices in the run directory (as strings).

    Args:
        conf: The configuration
        assert_trained: Whether to assert that the runs are trained.
            Defaults to True.

    Returns:
        A list of training run names.

    Raises:
        ValueError: If no runs are found and assert_trained is True.
    """
    runs: list[TrainRun] = []

    runs_dir = conf.run_dir / "runs"
    try:
        dirs_in_runs = [x for x in runs_dir.iterdir() if x.is_dir()]
        int_dirs_in_runs = [x for x in dirs_in_runs if x.name.isdigit()]
        if non_int_dirs := set(dirs_in_runs) - set(int_dirs_in_runs):
            logger.warning("Non-integer directories found: %s", [x.name for x in non_int_dirs])

        runs = sorted((x.name for x in int_dirs_in_runs), key=int)  # type: ignore[misc]
    except FileNotFoundError:
        pass

    if assert_trained and not runs:
        raise ValueError("No runs found, please train first!")

    return runs


SmiJsonDump: TypeAlias = dict[SamplingRun, dict[TrainName, list[SmiEntry]]]
"""Dumped unstructured SamplingEntry"""

SamplingLog: TypeAlias = dict[SamplingRun, dict[TrainName, SamplingEntry]]
"""Dictionary of SamplingEntries with sampling run/train name as keys."""
