"""Internal helper for converting SQLite to DuckDB.

This code is adapted from https://github.com/dridk/sqlite2duckdb
and is licensed under the MIT License.
"""

# MIT License
#
# Copyright (c) 2024 sacha schutz
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ift.external.simple_io._types import StrPath

logger = logging.getLogger(__name__)


def _ident(name: str) -> str:
    """Wrap a SQL identifier in double-quotes and escape any embedded quotes."""
    return '"' + name.replace('"', '""') + '"'


def sqlite_to_duckdb(sqlite_db: StrPath, duck_db: StrPath) -> None:
    """Converts a SQLite database file to a DuckDB database file.

    Args:
        sqlite_db: Path to the input SQLite file.
        duck_db: Path for the output DuckDB file.

    Raises:
        FileNotFoundError: If the input SQLite file does not exist.
        FileExistsError: If the output DuckDB file already exists.
        RuntimeError: If any database operations fail.
    """
    import duckdb

    sqlite_path = Path(sqlite_db)
    duck_path = Path(duck_db)

    if not sqlite_path.exists():
        raise FileNotFoundError(f"Input SQLite database not found: {sqlite_path}")
    if duck_path.exists():
        raise FileExistsError(f"Output DuckDB database already exists: {duck_path}")

    logger.info("Converting SQLite database at %s to DuckDB at %s", sqlite_path, duck_path)

    try:
        with duckdb.connect(str(duck_path)) as conn:
            db_names = conn.sql("SELECT database_name FROM duckdb_databases").fetchone()
            if not db_names:  # pragma: no cover
                raise RuntimeError("Failed to get database name")  # noqa: TRY301
            db_name = db_names[0]
            # Install and load the SQLite extension
            conn.execute("INSTALL sqlite; LOAD sqlite;")
            # Attach the SQLite database
            conn.execute(f"ATTACH '{sqlite_path}' AS __other (TYPE SQLITE);")

            # Get a list of tables from the attached SQLite database
            conn.execute("USE __other;")
            tables: list[tuple[str]] = conn.execute("SHOW tables;").fetchall()
            logger.info("Found %d tables to convert.", len(tables))

            conn.execute(f"USE {db_name};")
            # Copy each table
            for (table,) in tables:
                logger.debug("Copying table: %s", table)
                conn.execute(
                    f"CREATE TABLE {_ident(table)} AS SELECT * FROM __other.{_ident(table)};"  # noqa: S608
                )

            conn.execute("DETACH __other;")
    except Exception as e:
        duck_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to convert SQLite to DuckDB: {e}") from e

    logger.info("Conversion complete.")
