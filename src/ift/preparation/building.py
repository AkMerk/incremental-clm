"""Functions to remove the holdout from the filtered data and build the splits."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from tqdm import tqdm

from ift.constants import CHEMBL
from ift.external.chem_tools.fingerprints import FingerprintGenerator, MorganGenerator
from ift.external.simple_io import read_lines, read_pickled, write_lines, write_pickled
from ift.utils import mols_from_smis, skip_if_exists

if TYPE_CHECKING:
    from ift._types import Float32Array, StrPath

logger = logging.getLogger(__package__)

SeqSplits: TypeAlias = tuple[Sequence[str], Sequence[str], Sequence[str], Sequence[str]]
ListSplits: TypeAlias = tuple[list[str], list[str], list[str], list[str]]


@skip_if_exists
def _create_fps(
    save_path: StrPath, load_path: StrPath, name: str, n_jobs: int, fp_gen: FingerprintGenerator
) -> None:
    """Creates molecular fingerprints for a set of SMILES strings."""
    smis = read_lines(load_path)
    mols = mols_from_smis(smis, n_jobs)

    logger.info("Calculating %s for %s...", fp_gen.name, name)
    fps = fp_gen.get_many(mols, n_jobs)
    logger.debug("... done!")

    if isinstance(fps[0], np.ndarray):
        fps = np.vstack(fps)  # type: ignore[assignment]

    write_pickled(save_path, fps)


@skip_if_exists
def _create_ecfp_dist(
    save_path: StrPath, chembl_path: StrPath, target_path: StrPath, n_jobs: int, target: str
) -> None:
    """Creates a distance matrix based on ECFP fingerprints."""
    fps = read_pickled(chembl_path, np.ndarray | tuple, verify=False)
    target_fps = read_pickled(target_path, np.ndarray | tuple, verify=False)

    fp_gen = MorganGenerator()

    logger.info("Calculating ECFP distances for %s vs. chembl", target)
    chunk_size = 10000
    chunks = [fps[chunk : chunk + 10000] for chunk in range(0, len(fps), chunk_size)]
    all_sims: list[Float32Array] = []
    for chunk in tqdm(chunks, desc="Calculating ECFP distances"):
        sims: Float32Array = fp_gen.matrix_similarity(chunk, target_fps, n_jobs=n_jobs).max(axis=1)
        all_sims.append(sims)
    sims = np.concatenate(all_sims)

    dist = 1 - sims  # DISTANCE!!!
    logger.debug("... done! (%s)", dist.shape)

    np.save(save_path, dist)


@skip_if_exists
def _get_holdout(save_path: StrPath, load_path: StrPath, fp_cutoff: float) -> None:
    """Identifies indices of molecules to hold out."""
    dist: Float32Array = np.load(load_path)

    holdout = np.where(dist <= fp_cutoff)[0]
    np.save(save_path, holdout)


def build_fps(
    workspace: StrPath, target: str, fp_radius: int, fp_n_bits: int, fp_cutoff: float, n_jobs: int
) -> None:
    """Builds fingerprints and distance matrices for all datasets.

    This function manages the creation of fingerprints and distance matrices
    for both the ChEMBL dataset and all specified targets.

    Args:
        workspace: Workspace directory path.
        target: Name of the target.
        fp_radius: Radius of the ECFP fingerprints.
        fp_n_bits: Number of bits of the ECFP fingerprints.
        fp_cutoff: Cutoff distance for holdout selection.
        n_jobs: Number of parallel jobs to use.
    """
    workspace = Path(workspace)

    morgan_gen = MorganGenerator(fp_radius, fp_n_bits)

    load_path = workspace / f"data/filtered/{target}.txt"
    target_path = workspace / f"data/temp/fps_{target}.pkl"
    _create_fps(target_path, load_path, target, n_jobs, morgan_gen)

    if target != CHEMBL:
        chembl_path = workspace / f"data/temp/fps_{CHEMBL}.pkl"

        dist_to_path = workspace / f"data/temp/dist_to_{target}.npy"
        _create_ecfp_dist(dist_to_path, chembl_path, target_path, n_jobs, target)

        save_path = workspace / f"data/holdout/{target}.npy"
        _get_holdout(save_path, dist_to_path, fp_cutoff)


def create_dataset(full: Sequence[str], train_size: float, val_size: float) -> ListSplits:
    """Splits a dataset into training, validation, and test sets.

    Args:
        full: Full dataset of SMILES strings.
        train_size: Proportion of the dataset to use for training.
        val_size: Proportion of the dataset to use for validation.

    Returns:
        A tuple containing the full dataset, training, validation, and test sets.
    """
    from sklearn.model_selection import train_test_split

    train_ix, val_test = train_test_split(np.arange(len(full)), train_size=train_size)

    scaled_val_size = val_size / (1 - train_size)
    val_ix, test_ix = train_test_split(val_test, train_size=scaled_val_size)

    # TODO: Might throw an error if there are no molecules in the val or test set
    train = [full[ix] for ix in train_ix]
    val = [full[ix] for ix in val_ix]
    test = [full[ix] for ix in test_ix]

    return list(full), train, val, test


def _get_overlaps(excl: Sequence[str], full_all: SeqSplits) -> ListSplits:
    """Get overlaps between the full splits and the holdout-excluded data."""
    _, full_train, full_val, full_test = full_all

    excl_train = list(set(excl) & set(full_train))
    excl_val = list(set(excl) & set(full_val))
    excl_test = list(set(excl) & set(full_test))
    return (list(excl), excl_train, excl_val, excl_test)


def _save_set(workspace: StrPath, target: str, data: SeqSplits) -> None:
    """Saves a dataset split to a file."""
    set_names = ("full", "train", "val", "test")
    for set_name, set_content in zip(set_names, data, strict=True):
        save_path = Path(workspace) / f"data/training/{target}/{set_name}.txt"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        write_lines(save_path, set_content)


def _load_chembl_set(workspace: StrPath) -> SeqSplits:
    """Loads a dataset split from a file."""
    set_names = ("full", "train", "val", "test")
    data: list[list[str]] = []
    for set_name in set_names:
        load_path = Path(workspace) / f"data/training/{CHEMBL}/{set_name}.txt"
        data.append(read_lines(load_path))
    return tuple(data)


def build_splits(workspace: StrPath, target: str, train_size: float, val_size: float) -> None:
    """Builds all dataset splits for training, validation, and testing.

    Args:
        workspace: Workspace directory path.
        target: Name of the target.
        train_size: Proportion of data for the training set.
        val_size: Proportion of data for the validation set.
    """
    workspace = Path(workspace)
    filtered_path = workspace / f"data/filtered/{CHEMBL}.txt"
    full = read_lines(filtered_path)

    if target == CHEMBL:
        target_set = create_dataset(full, train_size, val_size)
    else:
        chembl_set = _load_chembl_set(workspace)

        holdout_path = workspace / f"data/holdout/{target}.npy"
        holdout: set[str] = set(np.load(holdout_path))
        excl = [smi for ix, smi in enumerate(full) if ix not in holdout]

        target_set = _get_overlaps(excl, chembl_set)
    _save_set(workspace, target, target_set)


__all__ = ["build_fps", "build_splits", "create_dataset"]
