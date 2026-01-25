"""Functions for splitting data into boxes.

Usage:
    >>> from ift.split import apply_split, SplittingMethod
    >>> from ift.backend.smis import StoredSmi
    >>> smis = [
            StoredSmi(smi="CCO", score=1.0), StoredSmi(smi="CCN", score=2.0),
            StoredSmi(smi="CCF", score=3.0), StoredSmi(smi="CCl", score=4.0)
        ]
    >>> apply_split(
            smis,
            n_boxes=2,
            split=SplittingMethod.DIFF_VALUES,
            holdout_frac=0.25
        )
    ([[StoredSmi(smi='CCO', score=1.0), StoredSmi(smi='CCN', score=2.0)],
    [StoredSmi(smi='CCF', score=3.0)], [StoredSmi(smi='CCl', score=4.0)],
    ["0_1.00-2.00_(2)", "1_2.00-4.00_(1)", "holdout"])
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from ift._types import TrainName
from ift.backend.smis import StoredSmi
from ift.constants import ALL, FULL, HOLDOUT, SCAFFOLDS
from ift.external.chem_tools import get_scaf_smi, mol_from_smi
from ift.setup import SplittingMethod
from ift.utils import split_sequence

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__package__)

ALLOWED_DIFF_VALUES = {2, 3, 4, 5, 6}
"""Allowed values for splitting method `focused`."""


def apply_split(  # noqa: C901
    smis: Sequence[StoredSmi],
    n_boxes: int,
    split: SplittingMethod,
    holdout_frac: float,
    rep: int | None = None,
) -> tuple[list[list[StoredSmi]], list[TrainName]]:
    """Splits data into boxes based on a specified method.

    Args:
        smis: List of `StoredSmi` objects.
        n_boxes: Number of boxes to split data into (not including the holdout box).
        split: Method to split data into boxes.
        holdout_frac: Ratio of data to keep in the holdout set.
        rep: Repetition number for random split. Defaults to None.

    Returns:
        Boxes and names of the boxes.

    Raises:
        ValueError: If the sum of boxes is not equal to the original list,
            is empty, or is invalid.
    """
    if n_boxes < 1:
        raise ValueError("n_boxes must be greater than 0")

    if not smis:
        raise ValueError("Dataset is empty")

    # Split all data into the "remaining" and HOLDOUT set
    remaining, holdout = _retain_holdout(smis, holdout_frac)

    boxes, names = _get_boxes_and_names(remaining, holdout, n_boxes, split, rep)

    n_in_boxes = sum(len(box) for box in boxes)

    if holdout_frac == 0.0:
        if split == SplittingMethod.HOLDOUT:
            raise ValueError("Holdout set is empty")
        if split == SplittingMethod.ALL:
            pass
        else:
            if not names[-1] == HOLDOUT:
                raise ValueError("Holdout set is not the last box")
            boxes, names = boxes[:-1], names[:-1]

    if split != SplittingMethod.HOLDOUT:
        if n_in_boxes != len(smis) and split != SplittingMethod.SCAFFOLDS:
            raise ValueError(f"Sum of boxes ({n_in_boxes}) != original list ({len(smis)})")
    elif n_in_boxes != len(holdout):
        raise ValueError(f"Sum of boxes ({n_in_boxes}) != original remaining list ({len(holdout)})")

    if not all(box for box in boxes):
        raise ValueError("Empty box(es) found")

    return boxes, names


def _retain_holdout(
    smis: Sequence[StoredSmi], holdout_frac: float
) -> tuple[list[StoredSmi], list[StoredSmi]]:
    """Retains a holdout set based on the holdout_frac, sort by score.

    Args:
        smis: Sequence of StoredSmi objects.
        holdout_frac: The ratio of data to retain in the holdout set.

    Returns:
        A tuple of remaining and the holdout set.

    Raises:
        ValueError: If the split produces empty boxes.
    """
    sorted_smis = sorted(smis)

    if holdout_frac == 0.0:
        logger.warning("Warning: holdout_frac is 0.0, holdout set is empty")
        return sorted_smis, []

    n_keep = int(len(sorted_smis) * holdout_frac)
    remaining = sorted_smis[:-n_keep]
    keep = sorted_smis[-n_keep:]

    if not keep or not remaining:
        raise ValueError("Split produced empty box(es)")

    return remaining, keep


def _get_boxes_and_names(
    remaining: list[StoredSmi],
    keep: list[StoredSmi],
    n_boxes: int,
    split: SplittingMethod,
    rep: int | None,
) -> tuple[list[list[StoredSmi]], list[TrainName]]:
    """Get the boxes and names based on the splitting method."""
    if split == SplittingMethod.VALUES:
        boxes, names = split_values(remaining, keep, n_boxes)
    elif split == SplittingMethod.FOCUSED:
        boxes, names = split_focused(remaining, keep, n_boxes)
    elif split == SplittingMethod.RANDOM:
        boxes, names = split_random(remaining, keep, n_boxes, rep=rep)
    elif split == SplittingMethod.SCAFFOLDS:
        boxes, names = split_scaffolds(remaining, keep, n_boxes)
    elif split == SplittingMethod.ALL:
        boxes, names = split_all(remaining, keep, n_boxes)
    elif split == SplittingMethod.HOLDOUT:
        boxes, names = split_holdout(remaining, keep, n_boxes)
    else:
        raise ValueError(f"Unknown splitting method: {split}")
    return boxes, names


def _build_values_name(ix: int, box: Sequence[StoredSmi]) -> TrainName:
    """Return name with scheme: `$IX_MIN-MAX_(LEN)`."""
    first, last = box[0].score, box[-1].score
    return TrainName(f"{ix}_{first:.2f}-{last:.2f}_({len(box)})")


def split_all(
    smis: list[StoredSmi], holdout: list[StoredSmi], n_boxes: int
) -> tuple[list[list[StoredSmi]], list[TrainName]]:
    """Split all data into a single box without a holdout set.

    Args:
        smis: SMILES to split.
        holdout: Holdout set.
        n_boxes: Number of boxes to split data into.

    Returns:
        A tuple with single box with all data and `ALL` as the name.

    Raises:
        ValueError: If the box size is not 1
    """
    if n_boxes != 1:
        raise ValueError("n_boxes must be 1 for 'all' method")

    return [smis + holdout], [ALL]


def split_holdout(
    smis: list[StoredSmi], holdout: list[StoredSmi], n_boxes: int
) -> tuple[list[list[StoredSmi]], list[TrainName]]:
    """Only keep the holdout set with the `holdout_frac` most actives.

    Args:
        smis: SMILES to split.
        holdout: Holdout set.
        n_boxes: Number of boxes to split data into.

    Returns:
        A tuple with a single box the holdout set and the `HOLDOUT` name.

    Raises:
        ValueError: If the box size is not 1
    """
    if n_boxes != 1:
        raise ValueError("n_boxes must be 1 for 'holdout' method")

    del smis  # unused

    return [holdout], [HOLDOUT]


def split_random(
    smis: list[StoredSmi], holdout: list[StoredSmi], n_boxes: int, rep: int | None
) -> tuple[list[list[StoredSmi]], list[TrainName]]:
    """Split data into boxes randomly and add the holdout set to the end.

    The names of the boxes are in the format: `$IX_(LEN_REP)`.

    Args:
        smis: SMILES to split.
        holdout: Holdout set.
        n_boxes: Number of boxes to split data into.
        rep: Repetition number for random split.

    Returns:
        `n_boxes` boxes with random data and the holdout set.

    Raises:
        ValueError: If the repetition number is not provided
    """
    if rep is None:
        raise ValueError("rep must be provided for 'random' method")

    indices: list[int] = np.random.permutation(len(smis)).tolist()
    boxes = split_sequence([smis[ix] for ix in indices], n_boxes)
    names = [TrainName(f"{ix}_({len(box)}_{rep})") for ix, box in enumerate(boxes)]
    return [*boxes, holdout], [*names, HOLDOUT]


def split_values(
    smis: list[StoredSmi], holdout: list[StoredSmi], n_boxes: int
) -> tuple[list[list[StoredSmi]], list[TrainName]]:
    """Split data into equal-sized boxes and increasing values plus the holdout set.

    The names of the boxes are in the format: `$IX_MIN-MAX_(LEN)`.

    Args:
        smis: SMILES to split.
        holdout: Holdout set.
        n_boxes: Number of boxes to split data into.

    Returns:
        A tuple with `n_boxes` boxes with increasing values and the holdout set.
        and the names of the boxes. Each contain the holdout set as the last box.
    """
    # Important for values / diff-values etc.
    sorted_smis = sorted(smis)

    # Split the data into boxes
    boxes = split_sequence(sorted_smis, n_boxes)
    names = [_build_values_name(ix, box) for ix, box in enumerate(boxes)]

    return [*boxes, holdout], [*names, HOLDOUT]


def split_focused(
    smis: list[StoredSmi], holdout: list[StoredSmi], n_boxes: int
) -> tuple[list[list[StoredSmi]], list[TrainName]]:
    """Split data into boxes based on different values.

    Creates boxes where the next box is half the size of the previous one.
    (e.g. 50, 75, 87.5, 93.75, 96.875 percentiles)

    The names of the boxes are in the format: `$IX_MIN-MAX_(LEN)`.

    Args:
        smis: SMILES to split.
        holdout: Holdout set.
        n_boxes: Number of boxes to split data into.

    Returns:
        A tuple with `n_boxes` boxes with decreasing sizes and increasing values.
        and the names of the boxes. Each contain the holdout set as the last box.

    Raises:
        ValueError: If the box size is not in `ALLOWED_DIFF_VALUES`
    """
    if n_boxes not in ALLOWED_DIFF_VALUES:
        raise ValueError(f"n_boxes must be in {ALLOWED_DIFF_VALUES} for 'diff-values' method")

    # important to sort the data
    smis = sorted(smis)

    # Create the percentile thresholds
    reversed_powers_of_two = [2**i for i in range(n_boxes)][::-1]
    cumsum = np.cumsum(reversed_powers_of_two)
    percentiles = 100 * cumsum / (2**n_boxes - 1)

    # apply the percentiles to the scores
    values = [x.score for x in smis]
    thresholds = [-np.inf] + [float(np.percentile(values, x)) for x in percentiles]

    # add the stored smis to the boxes
    boxes: list[list[StoredSmi]] = []
    for ix, lower in enumerate(thresholds[:-1]):
        box = [elem for elem in smis if lower < elem.score <= thresholds[ix + 1]]
        boxes.append(box)

    names = [_build_values_name(ix, box) for ix, box in enumerate(boxes)]

    return [*boxes, holdout], [*names, HOLDOUT]


def split_scaffolds(
    smis: list[StoredSmi], holdout: list[StoredSmi], n_boxes: int
) -> tuple[list[list[StoredSmi]], list[TrainName]]:
    """Split data into boxes based on scaffolds.

    The first box contains the Murcko scaffolds and the second box the full molecules.
    The names of the boxes are `SCAFFOLDS` and `FULL`.

    Args:
        smis: SMILES to split.
        holdout: Holdout set.
        n_boxes: Number of boxes to split data into.

    Returns:
        A tuple with the two boxes with Murcko scaffolds,
        full molecules and the holdout set
        and the names (`SCAFFOLDS`, `FULL`, `HOLDOUT`).

    Raises:
        ValueError: If the number of boxes is not 2
    """
    import pandas as pd

    if n_boxes != 2:  # noqa: PLR2004
        raise ValueError("n_boxes must be 2 for 'scaffolds' method")

    # Get the Murcko scaffolds
    scafs = [(get_scaf_smi(x.vmol), x.score) for x in smis]

    # only valids
    scafs = [scaf for scaf in scafs if mol_from_smi(scaf[0]) is not None]

    # remove duplicates
    smi_df = pd.DataFrame(scafs, columns=["smi", "score"])
    smi_df_grouped = smi_df.groupby("smi")["score"].mean().reset_index()

    # convert the back to StoredSmi objects
    scaf_scores = [
        StoredSmi(smi=x.smi, score=x.score) for x in smi_df_grouped.itertuples(index=False)
    ]

    # create the rdkit mol objects
    for x in scaf_scores:
        x.process()

    # return the Murcko scaffolds and the full molecules as separate boxes
    return [scaf_scores, smis, holdout], [SCAFFOLDS, FULL, HOLDOUT]
