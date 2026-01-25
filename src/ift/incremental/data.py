"""Functions for loading, splitting, and managing training data."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from ift._types import TrainName
from ift.backend.smis import StoredSmi
from ift.incremental.split import apply_split

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ift.setup import SplittingMethod


logger = logging.getLogger(__package__)

TrainData: TypeAlias = dict[TrainName, list[StoredSmi]]
"""Type alias for training data."""


def split_train_data(
    data: Sequence[StoredSmi], train_size: float
) -> tuple[list[StoredSmi], list[StoredSmi]]:
    """Creates a train and test data split from the input data.

    Args:
        data: Data to split.
        train_size: Fraction of data to use for training.

    Returns:
        A tuple containing the training and test data as lists of StoredSmi objects.

    Raises:
         ValueError: If the dataset is empty or resulting train or test data is empty.
    """
    if not data:
        raise ValueError("Empty data")

    # Get a random permutation of the indices
    random_indices = np.random.permutation(len(data))
    # Rearrange the data according to the permutation
    data = [data[ix] for ix in random_indices]

    # Assert enough data for training and testing
    if train_size == 1.0:
        logger.warning("Warning: All data used for testing")
        return data, data

    train_ix = int(train_size * len(data))

    if train_ix == 0:
        raise ValueError("Empty train set")

    # Split the data
    return data[:train_ix], data[train_ix:]


def build_data(
    series_smis: list[StoredSmi],
    split: SplittingMethod,
    n_boxes: int,
    holdout_frac: float,
    rep: int = -1,
) -> TrainData:
    """Splits data into boxes based on a splitting method.

    Args:
        series_smis: List of `StoredSmi` objects.
        split: Splitting method to use.
        n_boxes: The number of boxes to split the data into.
        holdout_frac: The ratio of data to keep for holdout set.
        rep: Repetition index for random splits.

    Returns:
        A TrainData object, which is dict of list of StoredSmis
            for train names.
    """
    boxes, names = apply_split(series_smis, n_boxes, split, holdout_frac, rep)

    for n, b in zip(names, boxes, strict=True):
        logger.info("Box %s: %d", n, len(b))

    return dict(zip(names, boxes, strict=True))


def stack_smis(
    name: TrainName, train_data: Mapping[TrainName, Sequence[StoredSmi]]
) -> list[StoredSmi]:
    """Gets previous training data for a model that is not reset.

    Args:
        name: Name of the current training data.
        train_data: All training data.

    Returns:
        Previous training data
    """
    previous_data: TrainData = {}
    for new_name, data in train_data.items():
        previous_data[new_name] = list(data)
        if new_name == name:
            break

    train_smis = [elem for box in previous_data.values() for elem in box]

    logger.debug("Stacked %d SMILES for novel exclusion", len(train_smis))
    return train_smis
