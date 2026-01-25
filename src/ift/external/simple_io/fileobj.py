"""Provides context managers for handling compressed and uncompressed file I/O.

This module simplifies working with files, whether they are on disk or in-memory,
and transparently handles various compression formats.

The main functions are:
- file_ctx: A versatile context manager that accepts either a file path or an
  already-open file object, allowing functions to be agnostic about their input source.
- read_compressed: A context manager that wraps a binary read buffer and
  automatically decompresses it based on its magic number.
- write_compressed: A context manager that wraps a binary write buffer and
  compresses the output according to a specified format.
- PigzFile: A file-like wrapper that uses the external `pigz` utility for
  parallel gzip compression.

Example:
    >>> from ift.external.simple_io import read_compressed, write_compressed, file_ctx
    >>>
    >>> # Automatically decompress a file while reading
    >>> with file_ctx("data.txt.zst", "rb") as f_in:
    >>>     with read_compressed(f_in) as f_decompressed:
    >>>         content = f_decompressed.read()
    >>>
    >>> # Write data with gzip compression using pigz for performance
    >>> with file_ctx("data.txt.gz", "wb") as f_out:
    >>>     with write_compressed(f_out, "gz") as f_compressed:
    >>>         f_compressed.write(b"This will be compressed.")
"""

from __future__ import annotations

import bz2
import gzip
import io
import logging
import lzma
import os
import shutil
import subprocess
from contextlib import AbstractContextManager, contextmanager, nullcontext
from multiprocessing import cpu_count
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

from typing_extensions import Buffer, Self

from ift.external.simple_io.magic import DEFAULT_LEVELS, Compression_T, Magic

if TYPE_CHECKING:
    import types
    from collections.abc import Generator

    from ift.external.simple_io._types import (
        BytesReader,
        BytesWriter,
        StrPath,
        TextReader,
        TextWriter,
    )

logger = logging.getLogger(__name__)


class PigzFile:
    """A write-only file-like object that uses the `pigz` utility for parallel gzip compression.

    This class provides a alternative to Python's standard `gzip`
    module by leveraging the external `pigz` command-line tool, which can use
    multiple CPU cores to speed up compression.

    Note:
        This class requires that `pigz` is installed and available in the system's PATH.
        It can only wrap file objects that have a real file descriptor (e.g., those
        from `open()`), not in-memory buffers like `io.BytesIO`.

    Attributes:
        fileobj: The underlying file object to write the compressed output to.
        level: The compression level (1-9).
        threads: The number of threads for `pigz` to use.
    """

    def __init__(self, f: BytesWriter, level: int | None = 9, threads: int = 4) -> None:
        """Initializes the PigzFile and starts the `pigz` subprocess.

        Args:
            f: The binary file writer to pipe compressed data to. Must have a fileno.
            level: The gzip compression level (1-9). Defaults to 9.
            threads: The number of threads to use. Defaults to 4. If < 0, uses all
                available CPUs.

        Raises:
            ValueError: If `pigz` is not found in the PATH, or if the provided
                file object `f` does not have a file descriptor.
        """
        pigz_bin = shutil.which("pigz")
        if not pigz_bin:
            raise ValueError("The 'pigz' executable was not found in your PATH.")

        try:
            f.fileno()
        except (AttributeError, io.UnsupportedOperation) as e:
            raise ValueError("requires a real file descriptor") from e

        self.fileobj = f
        self.level = level if level is not None else 9
        threads = cpu_count() if threads < 0 else threads
        self.threads = threads

        # Command: pigz -p <threads> -<level> -c (stdout)
        args = [pigz_bin, "-p", str(self.threads), f"-{self.level}", "-c"]
        self._process = subprocess.Popen(  # type: ignore[call-overload]  # noqa: S603
            args, stdout=self.fileobj, stdin=subprocess.PIPE
        )

    def write(self, s: Buffer, /) -> int:
        """Writes bytes to the `pigz` process's standard input.

        Args:
            s: The bytes to write and compress.

        Returns:
            The number of bytes written.
        """
        if self._process is None or self._process.stdin is None:  # pragma: no cover
            raise OSError("File is closed")
        return self._process.stdin.write(s)  # type: ignore[no-any-return]

    def flush(self) -> None:
        """Flush write buffer of underlying `pigz` process."""
        self._process.stdin.flush()

    def close(self) -> None:
        """Closes the `pigz` process's stdin and waits for it to terminate."""
        if self._process is not None:  # pragma: no branch
            if self._process.stdin:  # pragma: no branch
                self._process.stdin.close()
            self._process.wait()
            self._process = None

    def __enter__(self) -> Self:
        """Enters the context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        """Exits the context manager, ensuring the file is closed."""
        self.close()

    def fileno(self) -> int:
        """Returns underlying file descriptor."""
        return self.fileobj.fileno()


@overload
def file_ctx(
    file: str | os.PathLike[str] | TextReader, mode: Literal["r", "rt"]
) -> AbstractContextManager[TextReader]: ...


@overload
def file_ctx(
    file: str | os.PathLike[str] | TextWriter, mode: Literal["w", "wt"]
) -> AbstractContextManager[TextWriter]: ...


@overload
def file_ctx(
    file: str | os.PathLike[str] | BytesReader, mode: Literal["rb"]
) -> AbstractContextManager[BytesReader]: ...


@overload
def file_ctx(
    file: str | os.PathLike[str] | BytesWriter, mode: Literal["wb"]
) -> AbstractContextManager[BytesWriter]: ...


def file_ctx(
    file: StrPath | TextReader | TextWriter | BytesReader | BytesWriter,
    mode: Literal["r", "rt", "rb", "w", "wt", "wb"],
) -> AbstractContextManager[TextReader | TextWriter | BytesReader | BytesWriter]:
    """A flexible context manager that handles both file paths and file-like objects.

    If `file` is a path (string or Path object), it opens the file and returns a
    file object context manager. If `file` is already a file-like object, it
    returns a `nullcontext` that simply yields the object, making it usable
    within a `with` statement without any additional operations.

    This allows functions to seamlessly accept either a path or an open file.

    Args:
        file: A path to a file or an existing file-like object.
        mode: The mode for opening the file, used only if `file` is a path.

    Returns:
        A context manager that yields a file-like object.
    """
    if isinstance(file, (str, os.PathLike)):
        return Path(file).open(mode)
    return nullcontext(file)


@contextmanager
def read_compressed(f: BytesReader) -> Generator[BytesReader]:
    """Wraps a reading binary buffer, automatically decompressing it on the fly.

    This function inspects the "magic number" (the first few bytes) of the buffer
    to detect its compression format. It supports zstd, gzip, bzip2, and xz.
    If the file is not recognized as a supported compressed format, it is yielded
    as-is.

    Args:
        f: A readable binary file-like object.

    Yields:
        A readable binary file-like object that provides decompressed data.

    Raises:
        ValueError: If the file is a recognized binary format that is not a
            supported compression type.
    """
    magic = Magic.from_buffer(f)
    if magic is Magic.ZST:
        import zstandard

        decompressor = zstandard.ZstdDecompressor()
        with decompressor.stream_reader(f) as fc:  # type: ignore[arg-type]
            yield fc  # type: ignore[misc]
    elif magic is Magic.GZ:
        import rapidgzip  # type: ignore[import-not-found]

        with rapidgzip.RapidgzipFile(f) as fc:
            yield fc
    elif magic is Magic.BZ2:
        import rapidgzip

        with rapidgzip.IndexedBzip2File(f) as fc:
            yield fc
    elif magic is Magic.XZ:
        with lzma.LZMAFile(f, mode="rb") as fc:  # type: ignore[arg-type]
            yield fc
    elif magic is None:
        # Not a known compressed format, yield the original stream
        yield f
    else:
        raise ValueError(f"Unsupported binary file format for decompression: {magic}")


@contextmanager
def write_compressed(  # noqa: C901
    f: BytesWriter, compression: Compression_T | None = None, level: int | None = None
) -> Generator[BytesWriter]:
    """Wraps a writing binary buffer, compressing data on the fly.

    This function wraps a writable buffer to apply compression. The compression
    format is specified explicitly. For gzip, it will attempt to use the high-
    performance `pigz` utility if available.

    Args:
        f: A writable binary file-like object.
        compression: The compression algorithm to use ('zst', 'gz', 'bz2', 'xz').
            If None, no compression is applied.
        level: The compression level, which varies by algorithm. If None, a
            sensible default is used.

    Yields:
        A writable binary file-like object that compresses data before writing.

    Raises:
        ValueError: If an unsupported compression type is specified.
    """
    if compression and level is None:
        level = DEFAULT_LEVELS.get(compression)

    if compression is None:
        yield f
    elif compression == "zst":
        import zstandard

        compressor = zstandard.ZstdCompressor(level=level or 7, threads=-1)
        with compressor.stream_writer(f) as fc:  # type: ignore[arg-type]
            yield fc  # type: ignore[misc]
    elif compression == "gz":
        warning: str | None = None
        if not shutil.which("pigz"):
            warning = "pigz not found"
        try:
            f.fileno()
        except (AttributeError, io.UnsupportedOperation):
            warning = warning or "requires a real file descriptor"

        if warning:
            logger.warning("%s, falling back to standard gzip module.", warning)
            with gzip.GzipFile(fileobj=f, mode="wb", compresslevel=level or 9) as fc:
                yield fc
        else:
            with PigzFile(f, level=level, threads=-1) as fc:
                yield fc
    elif compression == "bz2":
        logger.warning("bz2 compression is not parallelized and can be slow.")
        with bz2.BZ2File(f, mode="wb", compresslevel=level or 9) as fc:
            yield fc
    elif compression == "xz":
        logger.warning("lzma/xz compression is not parallelized and can be slow.")
        if level is not None:
            logger.warning("Compression level is not supported for lzma/xz in Python.")
        with lzma.LZMAFile(f, mode="wb") as fc:  # type: ignore[arg-type]
            yield fc
    else:
        raise ValueError(f"Unsupported compression type: '{compression}'")
