"""Functions that manipulate molecules while tracking changes."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, TypeVar

from ift.external.chem_tools import auto_parallel, check_mol, filters, mol_to_smi
from ift.external.chem_tools.descriptors import calc_mol_weight
from ift.external.lstm_clm.vocab.encode import REGEX_PATTERNS, tokenize_string
from ift.utils import mols_from_smis

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from rdkit import Chem


R = TypeVar("R")


def tracked_remove_stereochemistry(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """Removes stereochemistry from a molecule and tracks if a change occurred.

    Args:
        mol: The input RDKit molecule.

    Returns:
        A tuple containing the modified molecule and a boolean indicating if a
        change was made.

    Raises:
        ValueError: If stereochemistry removal fails.
    """
    if mol_changed := filters.check_mol_for_change(mol, filters.remove_stereo):
        return mol_changed

    raise ValueError("Stereochemistry could not be removed")


def tracked_remove_salts(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """Removes salts from a molecule and tracks if a change occurred.

    Args:
        mol: The input RDKit molecule.

    Returns:
        A tuple containing the modified molecule and a boolean indicating if a
        change was made.

    Raises:
        ValueError: If salt removal fails.
    """
    if mol_changed := filters.check_mol_for_change(mol, filters.remove_salts):
        return mol_changed

    raise ValueError("Salts could not be removed")


def tracked_choose_largest_fragment(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """Chooses the largest fragment of a molecule and tracks if a change occurred.

    Args:
        mol: The input RDKit molecule.

    Returns:
        A tuple containing the modified molecule and a boolean indicating if a
        change was made.

    Raises:
        ValueError: If selecting the largest fragment fails.
    """
    if mol_changed := filters.check_mol_for_change(mol, filters.choose_largest_fragment):
        return mol_changed

    raise ValueError("Largest fragment could not be chosen")


def tracked_remove_isotopes(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """Removes isotope information from a molecule and tracks if a change occurred.

    Args:
        mol: The input RDKit molecule.

    Returns:
        A tuple containing the modified molecule and a boolean indicating if a
        change was made.
    """
    return filters.remove_isotopes(mol, return_info=True)


def tracked_neutralise_charges(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """Neutralizes charges in a molecule and tracks if a change occurred.

    Args:
        mol: The input RDKit molecule.

    Returns:
        A tuple containing the modified molecule and a boolean indicating if a
        change was made.
    """
    return filters.neutralise_charges(mol, return_info=True)


def track_change(
    mols: Sequence[Chem.Mol],
    func: Callable[[Chem.Mol], tuple[R, bool]],
    n_jobs: int,
    desc: str | None = None,
) -> tuple[list[R], int]:
    """Applies a function to a list of molecules and tracks changes.

    Args:
        mols: A sequence of RDKit molecules.
        func: A function that takes a molecule and returns a tuple of (result, bool)
            indicating if the result changed the input molecule.
        n_jobs: Number of parallel jobs to use.
        desc: Optional description for the progress bar.

    Returns:
        A tuple containing a list of the modified molecules/results and the total
        number of changes made.
    """
    verbose = 0 if bool(os.getenv("FILTER_NON_VERBOSE")) else 1
    mols_n_changed = auto_parallel(func, mols, n_jobs, desc=desc, verbose=verbose)

    changed_mols = [mol for mol, _ in mols_n_changed]
    changed = [changed for _, changed in mols_n_changed]
    return changed_mols, sum(1 for x in changed if x is True)


def remove_isotopes(mols: Sequence[Chem.Mol], n_jobs: int) -> tuple[list[Chem.Mol], int]:
    """Removes isotope information from a list of molecules.

    Args:
        mols: A sequence of RDKit molecules.
        n_jobs: Number of parallel jobs to use.

    Returns:
        A tuple containing the list of modified molecules and the total number of
        changes made.
    """
    return track_change(mols, tracked_remove_isotopes, n_jobs, desc="Removing isotopes")


def remove_salts(mols: Sequence[Chem.Mol], n_jobs: int) -> tuple[list[Chem.Mol], int]:
    """Removes salts from a list of molecules.

    Args:
        mols: A sequence of RDKit molecules.
        n_jobs: Number of parallel jobs to use.

    Returns:
        A tuple containing the list of modified molecules and the total number of
        changes made.
    """
    return track_change(mols, tracked_remove_salts, n_jobs, desc="Removing salts")


def remove_stereo(mols: Sequence[Chem.Mol], n_jobs: int) -> tuple[list[Chem.Mol], int]:
    """Removes stereochemistry from a list of molecules.

    Args:
        mols: A sequence of RDKit molecules.
        n_jobs: Number of parallel jobs to use.

    Returns:
        A tuple containing the list of modified molecules and the total number of
        changes made.
    """
    return track_change(
        mols, tracked_remove_stereochemistry, n_jobs, desc="Removing stereochemistry"
    )


def find_dups(mols: Sequence[Chem.Mol], n_jobs: int) -> tuple[list[Chem.Mol], int]:
    """Finds and removes duplicate molecules based on canonical SMILES.

    Args:
        mols: A sequence of RDKit molecules.
        n_jobs: Number of parallel jobs to use.

    Returns:
        A tuple containing the list of unique molecules and the total number of
        duplicates removed.
    """
    cans = auto_parallel(mol_to_smi, mols, n_jobs, desc="Converting mols to smiles")

    unique_cans = list(set(cans))

    unique_mols = mols_from_smis(unique_cans, n_jobs)

    return unique_mols, len(cans) - len(unique_cans)


def choose_largest_fragment(mols: Sequence[Chem.Mol], n_jobs: int) -> tuple[list[Chem.Mol], int]:
    """Chooses the largest fragment from a list of molecules.

    Args:
        mols: A sequence of RDKit molecules.
        n_jobs: Number of parallel jobs to use.

    Returns:
        A tuple containing the list of modified molecules and the total number of
        changes made.
    """
    return track_change(
        mols, tracked_choose_largest_fragment, n_jobs, desc="Choosing large fragment"
    )


def neutralise_charges(mols: Sequence[Chem.Mol], n_jobs: int) -> tuple[list[Chem.Mol], int]:
    """Neutralizes charges in a list of molecules.

    Args:
        mols: A sequence of RDKit molecules.
        n_jobs: Number of parallel jobs to use.

    Returns:
        A tuple containing the list of modified molecules and the total number of
        changes made.
    """
    return track_change(mols, tracked_neutralise_charges, n_jobs, desc="Neutralising charges")


def remove_invalids(mols: Sequence[Chem.Mol], n_jobs: int) -> tuple[list[Chem.Mol], int]:
    """Removes invalid molecules from a list of molecules.

    Args:
        mols: A sequence of RDKit molecules.
        n_jobs: Number of parallel jobs to use.

    Returns:
        A tuple containing the list of valid molecules and the number of invalid
        molecules removed.
    """
    valids = auto_parallel(check_mol, mols, n_jobs, desc="Checking validity")

    valid_mols = [mol for mol, valid in zip(mols, valids, strict=True) if valid]
    return valid_mols, len(mols) - len(valid_mols)


def remove_unwanted(mols: Sequence[Chem.Mol], n_jobs: int) -> tuple[list[Chem.Mol], int, list[str]]:
    """Removes molecules containing unwanted elements based on SMARTS patterns.

    Args:
        mols: A sequence of RDKit molecules.
        n_jobs: Number of parallel jobs to use.

    Returns:
        A tuple containing the list of valid molecules, the number of removed
        molecules, and a list of SMILES strings for the removed molecules.
    """
    verbose = 0 if bool(os.getenv("FILTER_NON_VERBOSE")) else 1

    filter_smarts = filters.build_filter_smarts()

    jobs = ((mol, filter_smarts) for mol in mols)
    contains_unwanted = auto_parallel(
        filters.check_for_unwanted_elems,
        jobs,
        n_jobs,
        desc="Removing unwanted elements",
        total=len(mols),
        verbose=verbose,
    )
    mols_suited = [
        mol for mol, contains in zip(mols, contains_unwanted, strict=True) if not contains
    ]

    mols_unsuited = [mol for mol, contains in zip(mols, contains_unwanted, strict=True) if contains]
    smis_unsuited = [mol_to_smi(mol) for mol in mols_unsuited]

    return mols_suited, len(mols) - len(mols_suited), smis_unsuited


def remove_heavy(
    mols: Sequence[Chem.Mol], n_jobs: int, molwt_cutoff: float = 1000
) -> tuple[list[Chem.Mol], int, list[str]]:
    """Removes molecules with a molecular weight above a specified cutoff.

    Args:
        mols: A sequence of RDKit molecules.
        n_jobs: Number of parallel jobs to use.
        molwt_cutoff: The maximum allowed molecular weight.

    Returns:
         A tuple containing the list of valid molecules, the number of removed
         molecules, and a list of SMILES strings for the removed molecules.
    """
    verbose = 0 if bool(os.getenv("FILTER_NON_VERBOSE")) else 1

    molwt = auto_parallel(
        calc_mol_weight, mols, n_jobs, desc="Calculating molecular weight", verbose=verbose
    )
    mols_suited = [mol for mol, wt in zip(mols, molwt, strict=True) if wt <= molwt_cutoff]

    mols_unsuited = [mol for mol, wt in zip(mols, molwt, strict=True) if wt > molwt_cutoff]
    smis_unsuited = [mol_to_smi(mol) for mol in mols_unsuited]

    return mols_suited, len(mols) - len(mols_suited), smis_unsuited


def remove_long(
    cans: list[str], n_jobs: int, max_len: int = 140
) -> tuple[list[str], int, list[str]]:
    """Removes SMILES strings that are too long when tokenized.

    Args:
        cans: A list of canonical SMILES strings.
        n_jobs: Number of parallel jobs to use. Unused here.
        max_len: Maximum allowed tokenized length.

    Returns:
         A tuple containing the list of valid SMILES strings, the number of removed
         SMILES strings, and a list of the removed SMILES strings.
    """
    del n_jobs  # Unused

    pattern = REGEX_PATTERNS[True]
    tokens = [tokenize_string(can, pattern, "", "")[1:-1] for can in cans]

    cans_suited = [can for can, token in zip(cans, tokens, strict=True) if len(token) <= max_len]

    cans_unsuited = [can for can, token in zip(cans, tokens, strict=True) if len(token) > max_len]
    return cans_suited, len(cans) - len(cans_suited), cans_unsuited


__all__ = [
    "choose_largest_fragment",
    "find_dups",
    "neutralise_charges",
    "remove_heavy",
    "remove_invalids",
    "remove_isotopes",
    "remove_long",
    "remove_salts",
    "remove_stereo",
    "remove_unwanted",
    "tracked_choose_largest_fragment",
    "tracked_neutralise_charges",
    "tracked_remove_isotopes",
    "tracked_remove_salts",
    "tracked_remove_stereochemistry",
]
