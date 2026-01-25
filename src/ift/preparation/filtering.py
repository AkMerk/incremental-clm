"""Functions for processing molecules."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from ift.dstruct import Struct
from ift.external.simple_io import read_structured, write_lines, write_structured
from ift.preparation.filter_fns import (
    choose_largest_fragment,
    find_dups,
    neutralise_charges,
    remove_heavy,
    remove_invalids,
    remove_isotopes,
    remove_long,
    remove_salts,
    remove_stereo,
    remove_unwanted,
)
from ift.utils import mols_from_smis, mols_to_cans

if TYPE_CHECKING:
    from ift._types import StrPath
    from ift.setup import Data

logger = logging.getLogger(__package__)

T = TypeVar("T")
R = TypeVar("R")


class FilterState(Struct):
    """The state of the filtering process.

    Inspect class for all available attributes.
    """

    total: int = 0
    dataset_duplicates: int = 0
    stereochemistry_removed: int = 0
    stereochemistry_duplicates: int = 0
    isotopes_removed: int = 0
    isotopes_duplicates: int = 0
    salts_removed: int = 0
    salts_removal_error: int = 0
    salts_duplicates: int = 0
    fragment_chosen: int = 0
    fragment_choice_error: int = 0
    fragment_duplicates: int = 0
    neutralised: int = 0
    neutralised_duplicates: int = 0
    unwanted_elements: int = 0
    too_heavy: int = 0
    too_long: int = 0
    final: int = 0

    unwanted_elements_smis: list[str] = []  # noqa: RUF012
    too_heavy_smis: list[str] = []  # noqa: RUF012
    too_long_smis: list[str] = []  # noqa: RUF012


def filter_smis(
    smis_path: StrPath, n_jobs: int, molwt_cutoff: float = 1000, max_len: int = 140
) -> tuple[list[str], FilterState]:
    """Filters SMILES strings, applying multiple steps and tracking changes.

    Args:
        smis_path: Path to the CSV file containing SMILES strings in the
            "canonical_smiles" column.
        n_jobs: Number of parallel jobs to use for processing.
        molwt_cutoff: Molecular weight cutoff to exclude heavy molecules.
        max_len: Maximum token length cutoff to exclude long molecules.
        verbose: Verbosity level.

    Returns:
        A tuple containing the filtered canonical SMILES strings and a `FilterState`
        object that tracks the filtering process.
    """
    import pandas as pd

    smis: list[str] = pd.read_csv(smis_path)["canonical_smiles"].tolist()

    unique_smis = list(set(smis))
    result = FilterState(total=len(smis), dataset_duplicates=len(smis) - len(unique_smis))

    mols = mols_from_smis(unique_smis, n_jobs)
    mols, result.stereochemistry_removed = remove_stereo(mols, n_jobs)
    mols, result.stereochemistry_duplicates = find_dups(mols, n_jobs)
    mols, result.isotopes_removed = remove_isotopes(mols, n_jobs)
    mols, result.isotopes_duplicates = find_dups(mols, n_jobs)
    mols, result.salts_removed = remove_salts(mols, n_jobs)
    mols, result.salts_removal_error = remove_invalids(mols, n_jobs)
    mols, result.salts_duplicates = find_dups(mols, n_jobs)
    mols, result.fragment_chosen = choose_largest_fragment(mols, n_jobs)
    mols, result.fragment_choice_error = remove_invalids(mols, n_jobs)
    mols, result.fragment_duplicates = find_dups(mols, n_jobs)
    mols, result.neutralised = neutralise_charges(mols, n_jobs)
    mols, result.neutralised_duplicates = find_dups(mols, n_jobs)
    mols, result.too_heavy, result.too_heavy_smis = remove_heavy(
        mols, n_jobs, molwt_cutoff=molwt_cutoff
    )
    mols, result.unwanted_elements, result.unwanted_elements_smis = remove_unwanted(mols, n_jobs)

    cans = mols_to_cans(mols, n_jobs)
    cans, result.too_long, result.too_long_smis = remove_long(cans, n_jobs, max_len=max_len)

    result.final = len(cans)
    return cans, result


def filter_data(workspace: StrPath, params: Data, max_len: int, target: str, n_jobs: int) -> None:
    """Filters raw data and stores results in the filtered directory.

    This function reads raw SMILES data from a specified path, applies a series of
    filtering operations, and writes the filtered SMILES to a new file.
    It also tracks the filtering state and saves it.

    Args:
        workspace: Path to the workspace.
        params: Data parameters specifying settings like molecular weight cutoff.
        max_len: Max token length.
        target: Name of the target or dataset being filtered.
        n_jobs: Number of parallel jobs to use for processing.
    """
    workspace = Path(workspace)

    results_path = Path(workspace) / "data/filtered/results.json"

    results = read_structured(results_path, dict[str, FilterState]) if results_path.exists() else {}

    raw_path = workspace / f"data/raw/{target}.txt"
    filtered_path = workspace / f"data/filtered/{target}.txt"

    if target in results and filtered_path.exists():
        logger.info("Filtering for %s already completed, skipping", target)
        return

    cans, res = filter_smis(raw_path, n_jobs, params.molwt_cutoff, max_len)
    write_lines(filtered_path, cans)
    results[target] = res
    write_structured(results_path, results, indent=4)


__all__ = ["FilterState", "filter_data", "filter_smis"]
