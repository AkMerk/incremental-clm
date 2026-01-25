"""Structure-Activity Relationship (SAR) data preparation pipeline."""

from __future__ import annotations

import logging
from pathlib import Path  # noqa: TC003

from ift.constants import DEFAULT_N_JOBS
from ift.download import get_files
from ift.dstruct import Struct
from ift.sar.filtering import SAR, filter_df, get_data, join_data
from ift.utils import get_workspace

logger = logging.getLogger(__package__)


class _Wrapper(Struct, rename="upper"):
    """Wrapper for SAR configuration."""

    sar: SAR


def sar_cli(
    sar_config: Path,
    chembl_like: str,
    bindingdb_like: str | None = None,
    n_jobs: int = DEFAULT_N_JOBS,
) -> None:
    """Runs the Structure-Activity Relationship (SAR) data preparation pipeline.

    Args:
        sar_config: Path to the SAR configuration file.
        chembl_like: Comma-seperated list of targets to query for in ChEMBL (pref_name).
        bindingdb_like: Comma-seperated list of targets to query for in BindingDB (display_name).
        n_jobs: Number of parallel jobs to use.
    """
    import polars as pl

    workspace = get_workspace()

    sar = _Wrapper.load(sar_config).sar

    save_dir = workspace / "sar"
    save_dir.mkdir(exist_ok=True)
    save_path = save_dir / "merged.csv"

    if save_path.exists():
        logger.info("Data already exists at %s, skipping", save_path)
        return

    # Run the SQL queries on the databases
    files = get_files()
    if not files.chembl_db or not files.bindingdb_db:
        raise FileNotFoundError("ChEMBL or BindingDB downloads not found")
    chembl_path, bdb_path = get_data(
        save_dir,
        files.chembl_db,
        chembl_like.split(","),
        files.bindingdb_db,
        bindingdb_like.split(",") if bindingdb_like else None,
    )

    # Read the processed data from the databases
    chembl = pl.read_csv(chembl_path)
    bdb = pl.read_csv(bdb_path) if bdb_path else None

    # Join the data frames
    # removes duplicates per source, and adds bindingdb data for new identifiers
    merged_df = join_data(chembl, bdb, n_jobs)

    # Filter out assay sets
    # mostly dependant on assay descriptions and number of unique SMILES strings
    merged_df = filter_df(merged_df, sar)

    merged_df.write_csv(save_path)

    logger.info("SAR selection finished, found %d series", merged_df["identifier"].n_unique())
