"""Public functions for data preparation."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from ift.constants import CHEMBL, DEFAULT_N_JOBS
from ift.download import get_files
from ift.preparation.building import build_fps, build_splits
from ift.preparation.filtering import filter_data
from ift.preparation.query import grab_data
from ift.setup import Settings, get_assets_root

logger = logging.getLogger(__package__)


def init_cli(workspace: Path) -> None:
    """Creates a new workspace with default settings and queries.

    Args:
        workspace: Path to the workspace directory.

    Raises:
        FileExistsError: If the workspace directory already exists.
    """
    workspace = Path(workspace)
    if workspace.exists():
        print(f"{workspace} already exists! Please provide a path to a new directory!")  # noqa: T201
        return
    workspace.mkdir()
    # Copying the default settings files and
    # queries (including the *.sql files) to the new directory
    try:
        assets_root = get_assets_root()
        # base settings
        shutil.copy(assets_root / "settings.toml", workspace / "settings.toml")
        (workspace / "data").mkdir()
        shutil.copytree(assets_root / "queries", workspace / "data" / "queries")
        (workspace / ".ift_workspace").touch()  # Mark as ift workspace
    except:
        shutil.rmtree(workspace)  # e.g. space is full
        logger.exception("Error occurred. Removing workspace.")
        raise

    print(f"Created workspace at {workspace}.")  # noqa: T201
    print(f"Please run 'cd {workspace}' before any other ift commands!")  # noqa: T201


def filter_cli(target: str, n_jobs: int = DEFAULT_N_JOBS) -> None:
    """Filters raw data, calculates fingerprints and generates data splits.

    Args:
        target: The target to filter data for.
        n_jobs: Number of parallel jobs to use.
    """
    workspace = Path()
    target = target.lower()

    workspace = Path(workspace)
    settings = Settings.load(workspace / "settings.toml")
    params = settings.data
    target_info = settings.targets.get(target)

    if target_info is None and target != CHEMBL:
        raise ValueError(f"Invalid target: {target}. Please define it in [TARGETS] first.")

    if target != CHEMBL:
        chembl_train_path = workspace / f"data/training/{CHEMBL}/train.txt"
        if not chembl_train_path.exists():
            raise ValueError("Run 'ift prepare chembl' before any other target!")

    # create directories
    for subdir_name in ("raw", "filtered", "holdout", "temp"):
        subdir = workspace / "data" / subdir_name
        subdir.mkdir(parents=True, exist_ok=True)

    save_path = workspace / f"data/raw/{target}.txt"

    files = get_files()

    if not files.chembl_db:
        raise FileNotFoundError("ChEMBL download not found")

    # get data from database
    if not save_path.exists():
        query_path = workspace / f"data/queries/query_{'target' if target_info else CHEMBL}.sql"
        grab_data(query_path, save_path, files.chembl_db, target_info)

    # filter raw data
    filter_data(workspace, settings.data, settings.model.max_len, target, n_jobs)

    fp = params.fp
    build_fps(workspace, target, fp.radius, fp.n_bits, fp.cutoff, n_jobs)
    split = params.split
    build_splits(workspace, target, split.train, split.val)

    print(f"Finished filtering the data for {target}")  # noqa: T201


__all__ = ["filter_cli", "init_cli"]
