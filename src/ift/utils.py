"""General utility functions for IFT, including file I/O and data handling."""

from __future__ import annotations

import itertools
import logging
import re
import sqlite3
import sys
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Concatenate, ParamSpec, TypeVar

import numpy as np

from ift.external.chem_tools import auto_parallel, mol_from_smi, mol_to_smi

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence

    from rdkit import Chem

    from ift._types import StrPath

logger = logging.getLogger(__package__)

T = TypeVar("T")
S_T = TypeVar("S_T", bound=str)
P = ParamSpec("P")


def get_workspace() -> Path:
    """Get the current path and assert it is a IFT workspace."""
    if not Path(".ift_workspace").is_file():
        print(  # noqa: T201
            "Commands other than 'init' must be run from an initialized workspace!", file=sys.stderr
        )
        raise SystemExit(1)
    return Path()


def mols_from_smis(smis: Sequence[str], n_jobs: int) -> list[Chem.Mol]:
    """Converts SMILES strings to RDKit Mol objects in parallel.

    Args:
        smis: A list of SMILES strings.
        n_jobs: The number of parallel jobs to use.

    Returns:
        A list of RDKit Mol objects.

    Raises:
        ValueError: If there are invalid SMILES strings in the input.
    """
    jobs = ({"smi": smi, "assert_valid": True} for smi in smis)

    return auto_parallel(mol_from_smi, jobs, n_jobs, desc="Converting smis to mols", verbose=1)


def mols_to_cans(mols: Sequence[Chem.Mol], n_jobs: int, assert_unique: bool = True) -> list[str]:
    """Converts RDKit Mol objects to canonical SMILES strings in parallel.

    Args:
        mols: A list of RDKit Mol objects.
        n_jobs: The number of parallel jobs to use.
        assert_unique: Whether to assert that the canonical SMILES are unique.
            Defaults to True.

    Returns:
        A list of canonical SMILES strings.

    Raises:
        ValueError: If assert_unique is True and there are duplicate canonical SMILES.
    """
    cans = auto_parallel(mol_to_smi, mols, n_jobs, desc="Converting mols to smis", verbose=1)

    if assert_unique and len(cans) != len(set(cans)):
        raise ValueError("Duplicate canonical smis in sample")

    return cans


def skip_if_exists(
    func: Callable[Concatenate[StrPath, P], None],
) -> Callable[Concatenate[StrPath, P], None]:
    """Skips the execution of a function if a file at the specified path already exists.

    Args:
        func: The function to wrap. Takes a path as its first argument.

    Returns:
        The wrapped function.
    """

    @wraps(func)
    def wrapper(save_path: StrPath, *args: P.args, **kwargs: P.kwargs) -> None:
        """Skipped function."""
        save_path = Path(save_path)
        if save_path.exists():
            logger.info("Save path exists for %s at %s", func.__name__, save_path)
            return
        func(save_path, *args, **kwargs)

    return wrapper


def unpack_iterable(iterable: Iterator[T] | Iterable[T], n_elems: int) -> list[T]:
    """Unpacks a specified number of elements from an iterable into a list.

    Args:
        iterable: An iterable of elements.
        n_elems: The number of elements to unpack.

    Returns:
        A list containing the unpacked elements.

    Raises:
        ValueError: If the iterator does not have enough elements.
    """
    iterator = iter(iterable)

    def _unpack_iterator() -> Iterator[T]:
        try:
            for _ in range(n_elems):
                yield next(iterator)
        except StopIteration as e:
            raise ValueError(f"Iterator did not have enough elements ({n_elems})") from e

    return list(_unpack_iterator())


def split_sequence(seq: Sequence[T], n_sublists: int) -> list[list[T]]:
    """Splits a sequence into a specified number of sublists using indices.

    Args:
        seq: The sequence to split.
        n_sublists: The number of sublists to split into.

    Returns:
        A list of sublists.
    """
    indices = np.array_split(np.arange(len(seq)), n_sublists)
    return [[seq[ix] for ix in indices] for indices in indices]


def get_step_sizes(step_size: int, max_size: int | None) -> Iterable[int]:
    """Generates a sequence of step sizes based on a given step size and maximum size.

    Args:
        step_size: The size of each step.
        max_size: The maximum size, if any.

    Returns:
        An iterable of step sizes.

    Raises:
         ValueError: if `step_size` or `max_size` is invalid.
    """
    # watch out for negative numbers
    if step_size < 1:
        raise ValueError("step size must be positive")
    if max_size is not None:
        if max_size < 1:
            raise ValueError("max size must be None or positive")
        if max_size < step_size:
            raise ValueError("max size must not be smaller than step size")

    sizes: Iterable[int]

    if max_size is None:
        sizes = itertools.repeat(step_size)
    else:
        steps = [0, *list(range(step_size, max_size, step_size)), max_size]
        sizes = (end - start for start, end in itertools.pairwise(steps))

    return sizes


@contextmanager
def _connect_naive_perp_db(weights: StrPath) -> Generator[sqlite3.Connection]:
    cache_path = Path(weights).with_suffix(".db")
    with sqlite3.connect(cache_path) as conn:
        cursor = conn.cursor()
        query = """\
            CREATE TABLE IF NOT EXISTS naive_perplexity (
                SMILES VARCHAR(256) PRIMARY KEY NOT NULL,
                PERPLEXITY FLOAT
            );
            """
        cursor.execute(query)
        conn.commit()
        yield conn


SQLITE_MAX_FUNCTION_ARG = 2**15 - 1


def set_multiple(weights: StrPath, mapping: Mapping[str, float | None]) -> None:
    """Caches calculated naive perplexities."""
    with _connect_naive_perp_db(weights) as conn:
        cursor = conn.cursor()

        # Prepare an upsert statement (INSERT or UPDATE)
        query = """
        INSERT INTO naive_perplexity (smiles, perplexity)
        VALUES (?, ?)
        ON CONFLICT(smiles) DO UPDATE SET perplexity = excluded.perplexity;
        """

        # Convert dictionary into a list of tuples and execute the query
        cursor.executemany(query, [(smiles, perplexity) for smiles, perplexity in mapping.items()])

        conn.commit()


def get_multiple(weights: StrPath, keys: set[str]) -> dict[str, float | None]:
    """Returns cached naive perplexities."""
    keys_ls = list(keys)
    result: dict[str, float | None] = {}
    with _connect_naive_perp_db(weights) as conn:
        cursor = conn.cursor()
        for start in range(0, len(keys), 2**14):
            batch = keys_ls[start : start + 2**14]
            query = f"SELECT smiles, perplexity FROM naive_perplexity WHERE smiles in ({', '.join('?' for _ in batch)});"  # noqa: S608, E501
            cursor.execute(query, batch)
            result.update(dict(cursor.fetchall()))
    return result


def has_whitespace(string: str) -> bool:
    """Has a string any kind of whitespace."""
    return bool(re.match(r"\s", string))


__all__ = [
    "get_multiple",
    "get_step_sizes",
    "mols_from_smis",
    "mols_to_cans",
    "set_multiple",
    "skip_if_exists",
    "split_sequence",
    "unpack_iterable",
]
