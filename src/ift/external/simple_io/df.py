"""Provides high-level utilities for working with Polars and Pandas DataFrames.

This module includes functions for executing SQL queries, converting database
formats (e.g., MySQL to DuckDB), and writing DataFrames to compressed CSV files.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from subprocess import PIPE
from typing import TYPE_CHECKING, Any

from ift.external.simple_io import _sqlite_converter
from ift.external.simple_io.fileobj import file_ctx, write_compressed
from ift.external.simple_io.io_utils import progress_viewer

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import pandas as pd
    import polars as pl
    from sqlalchemy import Select

    from ift.external.simple_io._types import StrPath

logger = logging.getLogger(__name__)

# Path to the awk script used for MySQL to SQLite conversion.
MYSQL2SQLITE_SCRIPT = Path(__file__).parent / "_assets/mysql2sqlite"


def execute_query(db_uri: str, query: str | Select[Any]) -> pl.DataFrame:
    """Executes a SELECT SQL query and returns the result as a Polars DataFrame.

    This function uses `connectorx` for most database connections, but falls
    back to `sqlalchemy` for DuckDB URIs, as `connectorx` does not support them.

    Args:
        db_uri: The database connection URI. For an up-to-date list of supported
            formats, see the `connectorx` documentation.
        query: The SELECT SQL query to execute.

    Returns:
        A Polars DataFrame containing the query result.
    """
    import polars as pl

    # `connectorx` (used by `pl.read_database_uri`) does not support duckdb,
    # but `pl.read_database` with a sqlalchemy connection does.
    if db_uri.startswith("duckdb://") or not isinstance(query, str):
        import sqlalchemy

        engine = sqlalchemy.create_engine(db_uri)
        with engine.connect() as conn:
            return pl.read_database(query, conn)

    return pl.read_database_uri(query, db_uri)


def convert_mysql_dump_to_sqlite(
    output_db_path: StrPath, input_dmp_path: StrPath, repl: Iterable[str] | None = None
) -> None:
    """Converts a MySQL dump file to a SQLite database using a pipeline of shell commands.

    This function requires `awk` (or `mawk`), `sed`, and `sqlite3` to be
    installed and available in the system's PATH. It chains these tools
    together to perform the conversion efficiently on large files.

    Args:
        output_db_path: The path for the output SQLite database file.
        input_dmp_path: The path to the input MySQL dump file.
        repl: An optional iterable of `sed` replacement patterns (e.g.,
            `'s/OLD/NEW/g'`) to apply during the conversion.

    Raises:
        FileNotFoundError: If the input dump file does not exist.
        RuntimeError: If required command-line tools are not found, or if any
            part of the conversion pipeline fails.
    """
    # Ensure required command-line tools are available
    awk_bin = shutil.which("mawk") or shutil.which("awk")
    sqlite_bin = shutil.which("sqlite3")
    sed_bin = shutil.which("sed")
    if not (awk_bin and sqlite_bin and sed_bin):
        raise RuntimeError("Required tools not found: please install mawk/awk, sed, and sqlite3.")

    output_path = Path(output_db_path)
    input_path = Path(input_dmp_path)

    if output_path.exists():
        logger.info("Output file already exists, skipping conversion: %s", output_path)
        return
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    logger.info("Converting MySQL dump to SQLite database...")
    sed_repl_args = [arg for elem in repl or [] for arg in ("-e", elem)]
    input_size = input_path.stat().st_size

    try:
        # S603: Binaries are trusted as they come from `shutil.which`.
        with (
            subprocess.Popen(  # noqa: S603
                [awk_bin, "-f", str(MYSQL2SQLITE_SCRIPT), str(input_path)], stdout=PIPE
            ) as awk_proc,
            subprocess.Popen(  # noqa: S603
                [sed_bin, "-e", "s/_binary//g", *sed_repl_args], stdin=awk_proc.stdout, stdout=PIPE
            ) as sed_proc,
            progress_viewer(sed_proc, input_size) as pv_proc,
            subprocess.Popen(  # noqa: S603
                [sqlite_bin, str(output_path)], stdin=pv_proc.stdout, stderr=PIPE
            ) as sqlite_proc,
        ):
            _, stderr = sqlite_proc.communicate()

        if sqlite_proc.returncode != 0 or output_path.stat().st_size == 0:
            error_msg = stderr.decode(errors="ignore").strip()
            raise RuntimeError(f"SQLite conversion pipeline failed: {error_msg}")  # noqa: TRY301
    except Exception:
        output_path.unlink(missing_ok=True)
        logger.exception(
            "Error during conversion, removing partially created file: %s", output_path
        )
        raise


def convert_sqlite_to_duckdb(output_path: StrPath, input_path: StrPath) -> None:
    """Converts a SQLite database file to a DuckDB database file.

    Args:
        output_path: The path for the output DuckDB file.
        input_path: The path to the input SQLite file.

    Raises:
        FileExistsError: If the output path already exists.
    """
    output_db_path = Path(output_path)
    if output_db_path.exists():
        logger.info("Output file already exists, skipping conversion: %s", output_db_path)
        return

    # The underlying converter can fail if paths contain hyphens.
    # To avoid this, we work in a temporary directory with symlinks.
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        # Use symlinks to avoid copying large database files
        linked_sqlite_path = tmp_path / "sqlite.db"
        linked_sqlite_path.symlink_to(Path(input_path).resolve())
        temp_duckdb_path = tmp_path / "duckdb.duckdb"

        _sqlite_converter.sqlite_to_duckdb(linked_sqlite_path, temp_duckdb_path)

        # Move the final database to the target destination
        # use move instead of rename because of cross-device link issue
        shutil.move(temp_duckdb_path, output_db_path)


def convert_mysql_dump_to_duckdb(
    output_db_path: StrPath, input_dmp_path: StrPath, repl: Iterable[str] | None = None
) -> None:
    """Converts a MySQL dump file to a DuckDB database.

    This is a two-step process that first converts the dump to a temporary
    SQLite database, and then converts the SQLite database to DuckDB.

    Args:
        output_db_path: The path for the output DuckDB file.
        input_dmp_path: The path to the input MySQL dump file.
        repl: Optional `sed` replacement patterns for the MySQL to SQLite step.
    """
    output_path = Path(output_db_path)
    if output_path.exists():
        logger.info("Output file already exists, skipping conversion: %s", output_path)
        return

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_sqlite_path = Path(tmp_dir) / "temp.sqlite"
        convert_mysql_dump_to_sqlite(temp_sqlite_path, input_dmp_path, repl)
        convert_sqlite_to_duckdb(output_path, temp_sqlite_path)

    logger.info("Successfully converted MySQL dump to DuckDB at: %s", output_path)


def select_rows(df: pl.DataFrame, indices: Sequence[int], temp_col: str = "_index") -> pl.DataFrame:
    """Selects rows from a Polars DataFrame by their integer indices.

    This method is more efficient for large selections than boolean masking if
    you already have the integer indices of the rows you want to keep.

    Args:
        df: The input Polars DataFrame.
        indices: A sequence of integer row indices to select.
        temp_col: The name for a temporary column used in the operation. This
            column must not already exist in the DataFrame.

    Returns:
        A new Polars DataFrame containing only the selected rows.

    Raises:
        ValueError: If `temp_col` already exists in the DataFrame's columns.
    """
    import polars as pl

    if temp_col in df.columns:
        raise ValueError(f"Temporary column '{temp_col}' already exists in the DataFrame.")

    return df.with_row_index(name=temp_col).filter(pl.col(temp_col).is_in(indices)).drop(temp_col)


def write_csv_compressed(
    save_path: StrPath,
    df: pl.DataFrame | pd.DataFrame,
    level: int = 7,
    index: bool = False,
    **kwargs: Any,
) -> None:
    """Writes a Polars or Pandas DataFrame to a Zstandard-compressed CSV file.

    This function provides a standardized way to save DataFrames in a compressed
    format, ensuring the `.csv.zst` suffix is used.

    Args:
        save_path: The destination file path. Must end in `.csv.zst`.
        df: The Polars or Pandas DataFrame to save.
        level: The Zstandard compression level (1-22). Defaults to 7.
        index: For Pandas DataFrames, whether to write the row index. Ignored
            for Polars DataFrames. Defaults to False.
        **kwargs: Additional keyword arguments passed to the underlying
            `.to_csv()` (Pandas) or `.write_csv()` (Polars) method.

    Raises:
        ValueError: If `save_path` does not end with the `.csv.zst` suffix.
    """
    save_path = Path(save_path)
    if save_path.suffixes[-2:] != [".csv", ".zst"]:
        raise ValueError("Output file path must have a '.csv.zst' suffix.")

    # Warn if user tries to specify unsupported arguments.
    for key in ("compression", "mode"):
        if kwargs.pop(key, None):
            logger.warning("'%s' is not a supported keyword argument and will be ignored.", key)

    with (
        file_ctx(save_path, mode="wb") as f,
        write_compressed(f, compression="zst", level=level) as fc,
    ):
        if type(df).__module__.startswith("pandas"):
            import pandas as pd

            if not isinstance(df, pd.DataFrame):  # pragma: no cover
                raise RuntimeError("Unsupported input")
            df.to_csv(fc, index=index, mode="wb", **kwargs)
        else:
            import polars as pl

            if not isinstance(df, pl.DataFrame):  # pragma: no cover
                raise RuntimeError("Unsupported input")
            if index:
                logger.warning("'index=True' is only supported for Pandas and will be ignored.")
            df.write_csv(fc, **kwargs)  # type: ignore[call-overload]
