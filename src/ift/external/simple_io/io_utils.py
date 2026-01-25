"""Provides high-level import and export functions for common data formats.

This module includes utilities for reading and writing JSON with high performance,
handling file backups atomically, and converting data between common library
formats (e.g., Matplotlib to Pillow). It aims to simplify common I/O
operations while providing robust error handling and optional dependencies.
"""

from __future__ import annotations

import io
import json
import logging
import os
import pickle
import shutil
import subprocess
import uuid
from contextlib import contextmanager
from pathlib import Path
from subprocess import PIPE
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from ift.external.simple_io.fileobj import file_ctx, read_compressed, write_compressed

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from matplotlib.figure import Figure
    from PIL import Image

    from ift.external.simple_io._types import (
        BytesReader,
        BytesWriter,
        Json_T,
        StrPath,
        TextReader,
        TextWriter,
    )
    from ift.external.simple_io.magic import Compression_T

logger = logging.getLogger(__name__)

T = TypeVar("T")
Lang_T = Literal["json", "toml"]


def _get_lang(
    f: StrPath | BytesReader | BytesWriter | TextWriter | TextReader, lang: Lang_T | None
) -> Lang_T:
    """Parse the language from the argument or the filename."""
    if lang:
        return lang
    if not isinstance(f, (str, os.PathLike)):
        raise ValueError("If a fileobj is provided, lang must be provided")  # noqa :TRY004
    f = Path(f)
    is_toml = ".toml" in f.suffixes
    is_json = ".json" in f.suffixes
    if not is_toml ^ is_json:
        raise ValueError("Provide lang or put either .json or .toml must be in the filename")
    return "toml" if is_toml else "json"


def _get_target_type(typ: str | type[T], ns: dict[str, type[Any]] | None) -> type[T]:
    from doctyper._typing import get_type_hints

    if isinstance(typ, str):
        # Create a placeholder function to resolve the string type hint
        def placeholder(x: str) -> None:  # pragma: no cover
            pass

        placeholder.__annotations__ = {"x": typ}
        hints = get_type_hints(placeholder, localns=ns)
        return hints["x"]  # type: ignore[no-any-return]

    if ns is not None:
        logger.warning("`ns` is ignored when `typ` is not a string.")
    return typ


def convert_figure(fig: Figure) -> Image.Image:
    """Converts a Matplotlib figure to a Pillow Image object.

    This function renders the figure to an in-memory buffer and then loads it
    as a Pillow Image, avoiding the need to save to a temporary file.

    Args:
        fig: The Matplotlib figure to convert.

    Returns:
        A Pillow Image object in PNG format.
    """
    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    return Image.open(buf)


def is_verbose(logger: logging.Logger) -> bool:
    """Checks if a logger is configured to an informational level (INFO or lower).

    Args:
        logger: The logger instance to check.

    Returns:
        True if the logger's effective level is INFO, DEBUG, or lower.
    """
    return logger.getEffectiveLevel() <= logging.INFO


def enc_hook(value: Any) -> Json_T:
    """Encoding hook for `msgspec` to handle custom Python types.

    This function is used during JSON serialization to convert types that are
    not natively supported by JSON into compatible formats.

    Supported conversions:
    - `pathlib.Path` -> `str`
    - `numpy` number types -> `int` or `float`

    Args:
        value: The Python object to encode.

    Returns:
        A JSON-serializable representation of the value.

    Raises:
        NotImplementedError: If the object's type is not supported.
    """
    import numpy as np

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.str_, str)):
        return str(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    raise NotImplementedError(f"Encoding not implemented for type: {type(value)}")


def dec_hook(typ: type[T], value: Json_T) -> T:
    """Decoding hook for `msgspec` to construct custom Python types from JSON.

    This function is used during JSON deserialization to convert raw values
    into specific Python types.

    Supported conversions:
    - `str` -> `pathlib.Path` (when the target type is `Path`)

    Args:
        typ: The target Python type that `msgspec` is trying to construct.
        value: The raw value from the JSON data.

    Returns:
        The constructed Python object.

    Raises:
        NotImplementedError: If a conversion for the target type is not defined.
    """
    if issubclass(typ, Path):
        return typ(value)  # type: ignore[arg-type]
    raise NotImplementedError(f"Decoding not implemented for type: {typ}")


def read_lines(read_from: StrPath | BytesReader, keepends: bool = False) -> list[str]:
    """Reads a file and returns its lines as a list of strings.

    Args:
        read_from: The file path or binary buffer to read from.
        keepends: Whether to include linebreaks in the output.

    Returns:
        A list of strings, each representing a line in the file.
    """
    with file_ctx(read_from, "rb") as f, read_compressed(f) as fc:
        content = fc.read()
    return content.decode().splitlines(keepends=keepends)


def write_lines(
    save_to: StrPath | BytesWriter,
    lines: Sequence[str],
    compression: Compression_T | None = None,
    level: int | None = None,
) -> None:
    """Writes a sequence of strings to a file, each on a new line.

    Args:
        save_to: The file path or binary buffer to write to.
        lines: The sequence of strings to write.
        compression: The compression format to use. If None, it's inferred from
            the file extension of `save_to` (if it's a path).
        level: The compression level to use, if applicable.
    """
    content = "\n".join(lines) + "\n"
    with file_ctx(save_to, "wb") as f, write_compressed(f, compression, level) as fc:
        fc.write(content.encode())


def read_pickled(
    read_from: StrPath | BytesReader,
    typ: str | type[T],
    ns: dict[str, type[Any]] | None = None,
    verify: bool = True,
) -> T:
    """Reads and decodes a pickled file into a specified type.

    Args:
        read_from: The file path or binary buffer to read from.
        typ: The target type to decode the file into. Can be a type object or
            a string representation of a type (e.g., "list[MyClass]").
        ns: An optional namespace dictionary for resolving type hints if `typ`
            is provided as a string.
        verify: Verify the type of the decoded content.
    """
    import msgspec

    target_type = _get_target_type(typ, ns)
    with file_ctx(read_from, "rb") as f, read_compressed(f) as fc:
        content = pickle.load(fc)
    return msgspec.convert(content, target_type) if verify else content


def write_pickled(
    save_to: StrPath | BytesWriter,
    data: Any,
    compression: Compression_T | None = None,
    level: int | None = None,
    protocol: int | None = None,
) -> None:
    """Encodes and writes an object to a pickled file.

    Args:
        save_to: The file path or binary buffer to write to.
        data: The data to serialize.
        compression: The compression format to use. If None, it's inferred from
            the file extension of `save_to` (if it's a path).
        level: The compression level to use, if applicable.
        protocol: The pickle protocol to use.
    """
    with file_ctx(save_to, "wb") as f, write_compressed(f, compression, level) as fc:
        pickle.dump(data, fc, protocol)


def read_structured(
    read_from: StrPath | BytesReader,
    typ: str | type[T],
    ns: dict[str, type[Any]] | None = None,
    dec_hook: Callable[[type[Any], Json_T], Any] = dec_hook,
    lang: Lang_T | None = None,
) -> T:
    """Reads and decodes a structured language file into a specified type.

    This function uses the `msgspec` library for decoding and
    automatically handles compressed files (.zst, .gz, .bz2, .xz).

    Args:
        read_from: The file path or binary buffer to read from.
        typ: The target type to decode the file into. Can be a type object or
            a string representation of a type (e.g., "list[MyClass]").
        ns: An optional namespace dictionary for resolving type hints if `typ`
            is provided as a string.
        dec_hook: Decoding hook for `msgspec`.
        lang: Language to read. If None, it is extracted from the `read_from` filename.

    Returns:
        The decoded data, cast to the specified type.

    Raises:
        ValueError: If no lang is provided, and it cannot be extracted
            from the `read_from` filename.
    """
    import msgspec

    lang = _get_lang(read_from, lang)

    target_type = _get_target_type(typ, ns)

    with file_ctx(read_from, "rb") as f, read_compressed(f) as fc:
        content = fc.read()

    if lang == "toml":
        return msgspec.toml.decode(content, type=target_type, dec_hook=dec_hook)
    return msgspec.json.decode(content, type=target_type, dec_hook=dec_hook)


def write_structured(
    save_to: StrPath | BytesWriter,
    data: Any,
    indent: int | None = None,
    compression: Compression_T | None = None,
    level: int | None = None,
    enc_hook: Callable[[Any], Json_T] = enc_hook,
    lang: Lang_T | None = None,
) -> None:
    """Serializes data to a JSON file with optional compression and indentation.

    This function uses `msgspec` for encoding. For indented JSON output, it first
    converts the data to JSON-compatible built-in types and then uses the
    standard `json` library for formatting.

    Args:
        save_to: The file path or binary buffer to write to.
        data: The data to serialize.
        indent: The number of spaces for indentation. If None, the output is compact.
            Only supported for JSON.
        compression: The compression format to use. If None, it's inferred from
            the file extension of `save_to` (if it's a path).
        level: The compression level to use, if applicable.
        enc_hook: Encoding hook for `msgspec`.
        lang: Language to read. If None, it is extracted from the `save_to` filename.

    Raises:
        ValueError: If no lang is provided, and it cannot be extracted from the
            `save_to` filename or `indent` is provided for non-JSON files.
    """
    import msgspec

    lang = _get_lang(save_to, lang)

    if indent is not None:
        if lang != "json":
            raise ValueError("Indent is only supported for JSON files")
        # Use the hook to convert custom types (like Path) to built-in types first.
        builtins_data = msgspec.to_builtins(data, enc_hook=enc_hook)
        # For indented output, use the standard library on the converted data.
        content = json.dumps(builtins_data, indent=indent).encode("utf-8")
    # For compact output, use msgspec's fast encoder.
    elif lang == "toml":
        content = msgspec.toml.encode(data, enc_hook=enc_hook)
    else:
        content = msgspec.json.encode(data, enc_hook=enc_hook)

    with file_ctx(save_to, "wb") as f, write_compressed(f, compression, level) as fc:
        fc.write(content)


@contextmanager
def backup_file(path: StrPath) -> Generator[None, None, None]:
    """A context manager to safely overwrite a file by creating a temporary backup.

    It renames the original file to `<filename>.<uuid>.old`. If the code within the
    `with` block completes successfully and creates a new file at the original
    path, the backup is deleted. If an exception occurs, the backup is kept,
    and a message is logged.

    Usage:
        >>> path = Path("my_data.csv")
        >>> try:
        >>>     with backup_file(path):
        >>>         # This code should create a new `my_data.csv`
        >>>         write_new_data(path)
        >>> except Exception as e:
        >>>     print(f"Operation failed, backup is at {path}.<uuid>.old")

    Args:
        path: The path to the file to be backed up and overwritten.

    Yields:
        None.

    Raises:
        FileNotFoundError: If a new file is not created at the original path
            by the end of the `with` block.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot create backup because the source file does not exist: {path}"
        )
    old_path = path.with_suffix(f"{path.suffix}.{uuid.uuid4()}.old")
    path.rename(old_path)
    try:
        yield
        if path.is_file():
            old_path.unlink(missing_ok=True)  # Success, remove backup
        else:
            # The operation should have created a new file
            raise FileNotFoundError(f"New file was not created at the target path: {path}")  # noqa: TRY301
    except Exception:
        logger.exception("Operation failed. Backup of original file stored at %s", old_path)
        raise


@contextmanager
def progress_viewer(
    input_proc: subprocess.Popen[bytes], size: int | None = None, diagnostic: bool = False
) -> Generator[subprocess.Popen[bytes], None, None]:
    """Pipes a subprocess's stdout through `pv` to display a progress bar.

    If the `pv` (pipe viewer) command is not found in the system's PATH, this
    context manager logs a message and acts as a no-op, yielding the original
    process.

    Args:
        input_proc: The subprocess whose stdout should be monitored. It must have
            been created with `stdout=PIPE`.
        size: The total size of the data stream in bytes, for `pv` to calculate
            ETA.
        diagnostic: If True, redirects `pv`'s stderr to a pipe, useful for
            capturing its output.

    Yields:
        A new `subprocess.Popen` object representing the `pv` process, or the
        original `input_proc` if `pv` is not available.

    Raises:
        ValueError: If the input process was not created with `stdout=PIPE`.
    """
    if input_proc.stdout is None:
        raise ValueError("Input subprocess must have its stdout piped.")

    pv_bin = shutil.which("pv")
    if not pv_bin:
        logger.info("`pv` not found, skipping progress bar.")
        yield input_proc
        return

    pv_args = [pv_bin]
    if size:
        pv_args.extend(["-s", str(size)])
    if diagnostic:
        pv_args.append("-f")

    # S603: `pv_bin` is trusted as it comes from `shutil.which`.
    with subprocess.Popen(  # noqa: S603
        pv_args,
        stdin=input_proc.stdout,
        stdout=PIPE,
        stderr=subprocess.PIPE if diagnostic else None,
    ) as pv_proc:
        yield pv_proc
