# %%
"""Grabbing data from ChEMBL and BindingDB databases."""

from __future__ import annotations

import logging
import tempfile
from html import unescape
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from tqdm import tqdm

from ift.dstruct import Struct
from ift.external.chem_tools import auto_parallel, mol_from_smi, mol_to_smi
from ift.external.chem_tools.descriptors import calc_internal_similarity_matrix
from ift.external.chem_tools.filters import choose_largest_fragment, remove_salts
from ift.external.chem_tools.fingerprints import MorganGenerator
from ift.preparation.query import grab_data
from ift.sar.process import process_bindingdb_data, process_chembl_data
from ift.setup import TargetInfo

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import polars as pl

    from ift._types import BoolArray, StrPath


logger = logging.getLogger(__package__)

PARENT = Path(__file__).parent


class FilterStep(Struct):
    """A single step with `keep` and `remove` patterns."""

    keep: set[str]
    """Whitelisted values"""
    remove: set[str]
    """Blacklisted values"""


class SAR(Struct):
    """Settings for the SAR filtering."""

    min_size: int
    """Minimum dataset size to be included in final output."""
    abs_similarity_threshold: float
    """The minimum mean similarity of an group to be included."""
    rel_similarity_threshold: float
    """The minimum similarity difference between the two lowest compounds.
    for the lowest compound to be removed."""
    prefix: FilterStep
    """Matches desc.startswith($PATTERN)"""
    infix: FilterStep
    """Matches $PATTERN in desc"""
    complete: FilterStep
    """Matches $PATTERN == desc"""
    manual: dict[str, str]
    """Manual selections (or exclusions with "@remove")."""


def _clean_single_smi(smi: str | float | None) -> str | None:
    """Cleans a single SMILES string."""
    if not smi:
        return None

    if isinstance(smi, float):
        return None

    mol = mol_from_smi(smi)

    if not mol:
        return None

    mol = remove_salts(mol)
    mol = choose_largest_fragment(mol)

    if not mol:
        return None

    return mol_to_smi(mol, isomeric=False)


def clean_smis(smis: Sequence[str | float | None], n_jobs: int) -> list[str | None]:
    """Removes salts, chooses largest fragment, return non-isomerics smiles."""
    return auto_parallel(_clean_single_smi, smis, n_jobs)


def clean_duplicates(
    chembl: pl.DataFrame, bindingdb: pl.DataFrame | None = None
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Removes duplicate entries based on SMILES and activity data."""
    index_cols = {"identifier", "type", "value_round", "smiles", "desc"}
    further_cols = {"unit", "title", "abstract", "comments", "species", "target"}

    chembl = chembl.drop(*further_cols).unique(index_cols)

    if bindingdb is not None:
        bindingdb = bindingdb.drop(*further_cols).unique(index_cols)

    return chembl, bindingdb


def clean_scores_descs(merged_df: pl.DataFrame) -> pl.DataFrame:
    """Rounds values, removes NaNs, and cleans descriptions."""
    import polars as pl

    if merged_df["value"].is_null().any() or merged_df["smiles"].is_null().any():
        raise ValueError("NaN values in SMILES or value")

    merged_df = merged_df.with_columns(
        pl.col("value").round(1),
        pl.col("value").round(0).cast(pl.Int64).alias("value_round"),
        pl.col("description").fill_null("").str.to_lowercase().alias("desc"),
    ).drop("description")
    unescaped = {desc: unescape(desc) for desc in merged_df["desc"].unique()}

    return merged_df.with_columns(pl.col("desc").replace_strict(unescaped).str.split(";").list[0])


def get_data(
    save_dir: StrPath,
    chembl_db: StrPath,
    chembl_like: str | Sequence[str],
    bindingdb_db: StrPath | None,
    bindingdb_like: str | Sequence[str] | None,
) -> tuple[Path, Path | None]:
    """Grabs data from ChEMBL and BindingDB databases.

    Args:
        save_dir: Directory to save the grabbed data.
        chembl_db: Path to the ChEMBL database.
        chembl_like: Identifier or identifiers to grab from ChEMBL.
        bindingdb_db: Path to the BindingDB database.
        bindingdb_like: Identifier or identifiers to grab from BindingDB.

    Returns:
        Paths to the processed ChEMBL and BindingDB data.
    """
    save_dir = Path(save_dir)
    if not save_dir.exists():
        raise FileNotFoundError(f"Directory {save_dir} does not exist")

    chembl_data = (chembl_db, process_chembl_data, chembl_like)

    bindingdb_data = (
        (bindingdb_db, process_bindingdb_data, bindingdb_like)
        if bindingdb_db and bindingdb_like
        else None
    )

    paths: dict[Literal["chembl", "bindingdb"], Path] = {}

    for source, data in (("chembl", chembl_data), ("bindingdb", bindingdb_data)):
        if not data:
            logger.warning("No data for %s. Skipping.", source)
            continue

        logger.info("Grabbing data from %s", source)

        db_path, func, like = data

        raw_path = save_dir / f"prep_raw_{source}.csv"
        processed_path = save_dir / f"prep_processed_{source}.csv"
        query_path = PARENT / f"queries/prep_query_{source}.sql"

        if processed_path.exists():
            logger.info("Processed data already exists at %s. Skipping.", processed_path)
            paths[source] = processed_path  # type: ignore[index]
            continue

        if raw_path.exists():
            logger.info("Raw data already exists at %s. Skipping.", raw_path)
        else:
            like = like if isinstance(like, str) else list(like)
            grab_data(query_path, raw_path, db_path, TargetInfo(like=like))

        func(processed_path, raw_path)

        paths[source] = processed_path  # type: ignore[index]

    return paths["chembl"], paths.get("bindingdb")


def join_data(chembl: pl.DataFrame, bdb: pl.DataFrame | None, n_jobs: int) -> pl.DataFrame:
    """Joins and cleans data from ChEMBL and BindingDB.

    Args:
        chembl: Processed ChEMBL DataFrame.
        bdb: Processed BindingDB DataFrame.
        n_jobs: Number of parallel jobs to use.

    Returns:
        A polars DataFrame with the joined and cleaned data.
    """
    import polars as pl

    unique_smiles: list[str] = chembl["smiles"].unique().to_list()
    if bdb is not None:
        unique_smiles += bdb["smiles"].unique().to_list()
        unique_smiles = list(set(unique_smiles))
    cleaned = dict(zip(unique_smiles, clean_smis(unique_smiles, n_jobs), strict=True))

    chembl = chembl.with_columns(pl.col("smiles").replace_strict(cleaned)).filter(
        pl.col("smiles").is_not_null()
    )
    chembl = clean_scores_descs(chembl)

    if bdb is not None:
        bdb = bdb.with_columns(pl.col("smiles").replace_strict(cleaned)).filter(
            pl.col("smiles").is_not_null()
        )
        bdb = clean_scores_descs(bdb)

    chembl, bdb = clean_duplicates(chembl, bdb)

    suffixes = ("", "_c", "_b")

    if bdb is None:
        merged_df = chembl
    else:
        bdb = bdb.filter(~pl.col("identifier").is_in(chembl["identifier"].to_list()))

        prev_size = len(chembl)
        merged_df = chembl.join(
            bdb, how="full", on=["identifier", "type", "value_round", "smiles", "desc"], suffix="_b"
        ).with_columns(
            [
                pl.coalesce(["identifier", "identifier_b"]).alias("identifier"),
                pl.coalesce(["type", "type_b"]).alias("type"),
                pl.coalesce(["value_round", "value_round_b"]).alias("value_round"),
                pl.coalesce(["smiles", "smiles_b"]).alias("smiles"),
                pl.coalesce(["desc", "desc_b"]).alias("desc"),  # keep just once
            ]
        )
        logger.info("Merged ChEMBL and BindingDB %d -> %d", prev_size, len(merged_df))

    for suffix in suffixes:
        if f"value{suffix}" not in merged_df.columns:
            continue
        merged_df = merged_df.with_columns(pl.col(f"value{suffix}").fill_null(-1.0))

    return merged_df


def too_dissimilar(
    smiles: Sequence[str], abs_threshold: float, rel_threshold: float
) -> Literal["all"] | int | None:
    """Checks if a set of SMILES strings are too dissimilar.

    Args:
        smiles: A list of SMILES strings.
        abs_threshold: Absolute threshold for similarity difference.
        rel_threshold: Relative threshold for average similarity.

    Returns:
        Index of the dissimilar smiles, "all" if the set is very dissimilar, else None.
    """
    if len(smiles) != len(set(smiles)):
        raise ValueError("SMILES strings are not unique")

    mols = [mol_from_smi(x, assert_valid=True) for x in smiles]
    gen = MorganGenerator(2, 2048)
    fps = gen.get_many(mols)
    internal_sim = calc_internal_similarity_matrix(fps)
    max_sim = internal_sim.max(axis=1)
    argsorted: list[int] = np.argsort(max_sim).tolist()

    min_ix = argsorted[0]
    min_ix2 = argsorted[1]

    if internal_sim.mean() < rel_threshold:
        return "all"

    if abs(max_sim[min_ix] - max_sim[min_ix2]) > abs_threshold:
        return min_ix

    return None


def remove_dissimilar(df: pl.DataFrame, abs_threshold: float, rel_threshold: float) -> pl.DataFrame:
    """Removes assays with too dissimilar SMILES strings.

    Args:
        df: A polars DataFrame containing assays and SMILES strings.
        abs_threshold: Absolute threshold for similarity difference.
        rel_threshold: Relative threshold for average similarity.

    Returns:
        A polars DataFrame with dissimilar assays removed.
    """
    import polars as pl

    df = df.with_row_index()
    groups = df.group_by("identifier")
    to_remove: list[int] = []
    for (identifier,), group in groups:
        smis = group["smiles"].unique().to_list()

        if (ix := too_dissimilar(smis, abs_threshold, rel_threshold)) is not None:
            if ix == "all":
                logger.info("Identifier too dissimilar: %s", identifier)
                to_remove.extend(group["index"].to_list())
            else:
                remove_smi = smis[ix]
                logger.info("Compound too dissimilar: %s -> %s", identifier, remove_smi)
                to_remove.extend(group.filter(pl.col("smiles") == remove_smi)["index"].to_list())

    return df.filter(~pl.col("index").is_in(to_remove)).drop("index")


def _str_filter(string: str, step: FilterStep, func: Callable[[str, str], bool]) -> bool | None:
    """Filters a description based on matching with given patterns."""
    if any(func(string, prefix) for prefix in step.keep):
        return True
    if any(func(string, prefix) for prefix in step.remove):
        return False
    return None


def _filter_size(series_df: pl.DataFrame, min_size: int) -> pl.DataFrame:
    """Filters the DataFrame based on minimum dataset size."""
    import polars as pl

    nsmiles = series_df.group_by("identifier").agg(pl.col("smiles").n_unique())
    series_df = series_df.with_columns(
        pl.col("identifier")
        .replace_strict(nsmiles["identifier"], nsmiles["smiles"])
        .alias("nsmiles")
    )
    series_df = series_df.filter(pl.col("nsmiles") >= min_size)
    return series_df.drop("nsmiles")


def _get_matrix(sets: Sequence[set[Any]], func: Callable[[set[Any], set[Any]], bool]) -> BoolArray:
    """Creates a matrix of the boolean relation between sets."""
    subset_matrix = np.zeros((len(sets), len(sets)), dtype=np.bool_)

    for ix, sset in enumerate(sets):
        for jx, sset2 in enumerate(sets):
            if ix == jx:
                subset_matrix[ix, jx] = True
            else:
                subset_matrix[ix, jx] = func(sset, sset2)
    return subset_matrix


def filter_descs(
    descs: Sequence[str], prefix: FilterStep, infix: FilterStep, complete: FilterStep
) -> list[str]:
    """Filters assay descriptions based on provided filter steps.

    Args:
        descs: List of descriptions to filter
        prefix: Filterstep with prefix patterns.
        infix: Filterstep with infix patterns.
        complete: Filterstep with complete patterns.

    Returns:
         List of filtered descriptions.
    """
    descs_set = set(descs)

    remaining: list[str] = []

    keep: list[str] = []

    def _prefix(desc: str, step: FilterStep) -> bool | None:
        return _str_filter(desc, step, lambda desc, other: desc.startswith(other))

    def _infix(desc: str, step: FilterStep) -> bool | None:
        return _str_filter(desc, step, lambda desc, other: other in desc)

    for desc in descs_set:
        prefix_step = _prefix(desc, prefix)
        infix_step = _infix(desc, infix)
        complete_step = _infix(desc, complete)
        steps = (prefix_step, infix_step, complete_step)

        if any(x is False for x in steps):
            continue

        if any(steps):
            keep.append(desc)
            continue

        remaining.append(desc)

    logger.info("Unsorted descriptions: %s", len(remaining))
    logger.info("Matching descriptions: %s", len(keep))
    logger.info("Total descriptions: %s", len(descs_set))
    return keep


def _dump_curr_group(data: pl.DataFrame) -> str:
    """Dumps the current DataFrame to a temporary file."""
    with tempfile.NamedTemporaryFile(
        "w", dir=Path(), prefix="group", suffix=".csv", delete=False
    ) as f:
        data.write_csv(f.name)
        return f.name


def select_assay_per_identifier(  # noqa: C901
    merged_df: pl.DataFrame, manual: dict[str, str], min_size: int
) -> pl.DataFrame:
    """Selects a single assay (or all if different smiles) per identifier.

    Args:
        merged_df: The DataFrame with merged assay data
        manual: Dictionary to manually select specific assays.
        min_size: Minimum dataset size.

    Returns:
        A filtered DataFrame with a single assay per identifier
    """
    import polars as pl

    def _get_subset_matrix(sets: Sequence[set[Any]]) -> BoolArray:
        """Get a matrix of the subset relation between sets."""
        return _get_matrix(sets, lambda a, b: a.issubset(b))

    def _get_equal_matrix(sets: Sequence[set[Any]]) -> BoolArray:
        """Get a matrix of the equal relation between sets."""
        return _get_matrix(sets, lambda a, b: a == b)

    final_data: list[pl.DataFrame] = []

    groups: list[tuple[tuple[str], pl.DataFrame]] = list(merged_df.group_by("identifier"))
    for (group,), raw_data in tqdm(groups):
        data = raw_data.sort("value_round").unique(["smiles", "desc"], keep="first")
        if data["smiles"].n_unique() < min_size:
            continue

        if data["desc"].n_unique() == 1:
            final_data.append(data)
            continue

        if sel := manual.get(group):
            if sel == "@remove":
                continue
            data = data.filter(pl.col("desc") == sel)
            final_data.append(data)
            continue

        descs = list(data.group_by("desc"))

        smiles_sets = [set(x["smiles"]) for _, x in descs]

        equal_matrix = _get_equal_matrix(smiles_sets)
        if equal_matrix.all():
            raise ValueError(
                f"all smiles are equal for {group}: View group at {_dump_curr_group(data)}."
            )

        if len(set.union(*smiles_sets)) == len(data):
            final_data.append(data)
            continue

        subset_matrix = _get_subset_matrix(smiles_sets)

        all_subset: BoolArray = subset_matrix.all(axis=0).nonzero()[0]
        if all_subset.size:
            if len(all_subset) > 1:
                raise AssertionError("more than one subset contains all other ==> equal")

            data = descs[all_subset[0]][1]
            final_data.append(data)
            continue

        xor_diagonal = np.logical_xor(subset_matrix, np.eye(len(subset_matrix), dtype=np.bool_))
        some_subset = xor_diagonal.nonzero()
        if some_subset[0].size:
            raise ValueError(
                f"some smiles are subset for {group}: View group at {_dump_curr_group(data)}."
            )

        descs_stats = {desc: df["smiles"].n_unique() for desc, df in descs}

        raise AssertionError(
            f"no case matched, add the selection to manuals mapping for {group}: {descs_stats}. View group at {_dump_curr_group(data)}."  # noqa: E501
        )

    final_data = [x for x in final_data if x["smiles"].n_unique() >= min_size]

    return pl.concat(final_data)


def filter_df(merged_df: pl.DataFrame, settings: SAR) -> pl.DataFrame:
    """Filters the merged DataFrame based on various criteria.

    Args:
        merged_df: DataFrame with merged assay data.
        settings: Settings object with filter parameters.

    Returns:
         Filtered polars DataFrame.
    """
    import polars as pl

    merged_df = merged_df.filter(~pl.col("identifier").str.starts_with("PATENT:"))

    descs = filter_descs(
        merged_df["desc"].unique().to_list(), settings.prefix, settings.infix, settings.complete
    )
    merged_df = merged_df.filter(pl.col("desc").is_in(descs))

    merged_df = select_assay_per_identifier(merged_df, settings.manual, settings.min_size)

    merged_df = remove_dissimilar(
        merged_df, settings.abs_similarity_threshold, settings.rel_similarity_threshold
    )

    merged_df = _filter_size(merged_df, settings.min_size)

    if "value_b" in merged_df.columns:
        merged_df = merged_df.with_columns(
            pl.when(pl.col("value") == -1.0)
            .then(None)
            .otherwise(pl.col("value"))
            .fill_null(pl.col("value_b"))
            .alias("value")
        )
        if merged_df["value"].is_null().any() or (merged_df["value"] <= 0.0).any():
            raise ValueError("Some values are not valid")

    return (
        merged_df.with_columns(-pl.col("value").log10() + 9)
        .rename({"desc": "description"})
        .select("identifier", "smiles", "value", "type", "description", "assay_type")
    )
