"""A collection of IO helper functions."""

from __future__ import annotations

from ift.external.simple_io.colored_handler import (
    add_colored_handler,
    create_colored_formatter,
    create_colored_handler,
)
from ift.external.simple_io.df import (
    convert_mysql_dump_to_duckdb,
    convert_mysql_dump_to_sqlite,
    convert_sqlite_to_duckdb,
    execute_query,
    select_rows,
    write_csv_compressed,
)
from ift.external.simple_io.extract import decompress_tar, extract_archive, extract_file
from ift.external.simple_io.fileobj import PigzFile, file_ctx, read_compressed, write_compressed
from ift.external.simple_io.io_utils import (
    backup_file,
    convert_figure,
    dec_hook,
    enc_hook,
    is_verbose,
    progress_viewer,
    read_lines,
    read_pickled,
    read_structured,
    write_lines,
    write_pickled,
    write_structured,
)
from ift.external.simple_io.magic import Magic

__version__ = "0.2.6"

__all__ = [
    "Magic",
    "PigzFile",
    "add_colored_handler",
    "backup_file",
    "convert_figure",
    "convert_mysql_dump_to_duckdb",
    "convert_mysql_dump_to_sqlite",
    "convert_sqlite_to_duckdb",
    "create_colored_formatter",
    "create_colored_handler",
    "dec_hook",
    "decompress_tar",
    "enc_hook",
    "execute_query",
    "extract_archive",
    "extract_file",
    "file_ctx",
    "is_verbose",
    "progress_viewer",
    "read_compressed",
    "read_lines",
    "read_pickled",
    "read_structured",
    "select_rows",
    "write_compressed",
    "write_csv_compressed",
    "write_lines",
    "write_pickled",
    "write_structured",
]
