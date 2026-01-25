"""Provides functions to extract files from various archive formats.

This module offers high-level utilities for decompressing single files and
extracting members from archives like .zip and .tar.*. It intelligently
leverages fast, external command-line tools (like `tar` and `rapidgzip`)
when available, falling back to pure Python implementations for portability.

The main functions are:
- extract_file: Decompresses a single file (e.g., .gz, .zst).
- extract_archive: Extracts a specific member from a .zip or .tar.* archive.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

from ift.external.simple_io.fileobj import file_ctx, read_compressed
from ift.external.simple_io.magic import DEFAULT_SUFFIXES, Compression_T, Magic

if TYPE_CHECKING:
    from collections.abc import Collection

    from ift.external.simple_io._types import BytesReader, StrPath

logger = logging.getLogger(__name__)

# Use a buffer size that matches shutil's default for efficient I/O
BUF_SIZE: int = shutil.COPY_BUFSIZE  # type: ignore[attr-defined]


class TarInfo(NamedTuple):
    """Encapsulates information about the system's `tar` executable.

    Attributes:
        executable: The path to the `tar` command.
        version: The detected family of the `tar` command ('gnu' or 'bsd').
    """

    executable: Path
    version: Literal["gnu", "bsd"]


@lru_cache(maxsize=1)  # Assumes that system tools don't change during runtime
def _get_tar_info() -> TarInfo | None:
    """Detects the system's `tar` command and its version family.

    Returns:
        A TarInfo object if a compatible `tar` executable is found, else None.
    """
    tar_bin = shutil.which("tar")
    if not tar_bin:
        return None

    tar_path = Path(tar_bin)
    try:
        # S603: `tar_path` is trusted as it comes from `shutil.which`.
        output = subprocess.check_output([tar_path, "--version"], text=True, stderr=subprocess.PIPE)  # noqa: S603
        output_lower = output.lower()
        if "gnu" in output_lower:
            return TarInfo(tar_path, "gnu")
        if "bsd" in output_lower:  # pragma: no cover
            return TarInfo(tar_path, "bsd")
        return None  # pragma: no cover
    except (subprocess.CalledProcessError, FileNotFoundError):  # pragma: no cover
        return None


def _extract_tar_python(
    input_obj: StrPath | BytesReader, output_dir: StrPath, members: Collection[str] | None = None
) -> None:
    """Extracts a tar archive using Python's built-in `tarfile` module."""
    member_set = set(members) if members else None
    extracted = []

    tar_ref: tarfile.TarFile
    with (
        file_ctx(input_obj, "rb") as f_in,
        read_compressed(f_in) as fc,
        # use stream mode for reading
        tarfile.open(fileobj=fc, mode="r|") as tar_ref,  # type: ignore[call-overload]
    ):
        for member in tar_ref:
            if not member_set or member.name in member_set:
                tar_ref.extract(member, output_dir)
                extracted.append(member.name)

    if member_set and (missing := member_set - set(extracted)):
        raise FileNotFoundError(f"Could not find members in archive: {', '.join(missing)}")


def _extract_tar_external(
    input_file: StrPath, output_dir: StrPath, members: Collection[str] | None
) -> None:
    """Extracts a .tar.gz archive using the system `tar` and `rapidgzip` for performance."""
    tar_info = _get_tar_info()
    if not tar_info:  # Should be pre-checked, but as a safeguard
        raise RuntimeError("External tar command not found.")

    members = members or []

    # Choose the correct flag for a custom compression program
    compress_flag = "--use-compress-program" if tar_info.version == "bsd" else "-I"
    # Construct the command to pipe rapidgzip into tar
    decompress_cmd = f"{sys.executable} -c 'from rapidgzip import cli; cli()' -d"

    proc = subprocess.Popen(  # noqa: S603
        [
            tar_info.executable,
            compress_flag,
            decompress_cmd,
            "-C",
            str(output_dir),
            "-xf",
            str(input_file),
            *members,
        ],
        stderr=subprocess.PIPE,
    )
    _, err_bytes = proc.communicate()
    if proc.returncode != 0:
        error_message = err_bytes.decode(errors="ignore").strip()
        raise OSError(f"Failed to extract tar archive with external command: {error_message}")


def decompress_tar(
    input_file: StrPath, output_dir: StrPath, members: str | Collection[str] | None = None
) -> None:
    """Decompresses a .tar, .tar.* archive file using the best available method.

    This function acts as a dispatcher. It will attempt to use a fast, external
    `tar` command with `rapidgzip` for .tar.gz files. If that method is not
    available or the file is a different .tar format, it falls back to Python's
    built-in `tarfile` library.

    Args:
        input_file: The path to the archive file.
        output_dir: The directory to extract the archive to.
        members: A single member or a collection of members to extract. If None,
            the entire archive is extracted.

    Raises:
        ValueError: If the input file is not a supported tar archive format.
        FileNotFoundError: If a specified member cannot be found in the archive.
        OSError: If the external extraction process fails.
    """
    input_path = Path(input_file)
    output_path = Path(output_dir)
    member_list = [members] if isinstance(members, str) else list(members or [])

    suffixes = input_path.suffixes
    is_tar = ".tar" in suffixes
    tar_pos: int | None = None
    compression_suffix: Literal[Compression_T] | None = None
    if is_tar:
        tar_pos = suffixes.index(".tar")
        if len(suffixes) > tar_pos + 1:
            next_suffix = suffixes[tar_pos + 1][1:]
            if next_suffix in DEFAULT_SUFFIXES:  # pragma: no branch
                compression_suffix = next_suffix  # type: ignore[assignment]

    if not is_tar:
        raise ValueError(f"Unsupported archive type: {''.join(suffixes)}")

    # Fast path: Use external `tar` + `rapidgzip` for `.tar.gz` if available.
    if compression_suffix == "gz" and _get_tar_info():
        _extract_tar_external(input_path, output_path, member_list)
    else:
        # Fallback to pure Python for all other .tar.* formats or if `tar` is missing.
        if compression_suffix == "gz":
            logger.warning("Falling back to pure Python tar extraction; this may be slow.")
        _extract_tar_python(input_path, output_path, member_list)


@overload
def extract_file(compressed_file: StrPath, output_file: None) -> bytes: ...
@overload
def extract_file(compressed_file: StrPath, output_file: StrPath) -> None: ...
def extract_file(compressed_file: StrPath, output_file: StrPath | None) -> bytes | None:
    """Decompresses a single file (e.g., .gz, .zst).

    This function uses an efficient, stream-based approach to decompress a file,
    leveraging libraries like `rapidgzip` where applicable via `read_compressed`.

    Args:
        compressed_file: Path to the compressed file.
        output_file: If provided, the path to save the decompressed file. If
            the path already exists, extraction is skipped. If None, the
            decompressed content is returned as bytes.

    Returns:
        The decompressed file content as bytes if `output_file` is None.
        Otherwise, returns None.
    """
    output_dest: BytesIO | Path | None = None
    if output_file:
        output_dest = Path(output_file)
        if output_dest.exists():
            logger.info("%s already exists. Extraction skipped.", output_dest)
            return None
    else:
        output_dest = BytesIO()

    logger.info("Extracting %s...", compressed_file)
    with (
        file_ctx(output_dest, "wb") as f_out,
        file_ctx(compressed_file, "rb") as f_in,
        read_compressed(f_in) as f_decompressed,
    ):
        shutil.copyfileobj(f_decompressed, f_out, length=BUF_SIZE)

    if isinstance(output_dest, Path):
        logger.info("Extracted %s to %s.", compressed_file, output_dest)
        return None
    return output_dest.getvalue()


def extract_archive(
    compressed_archive: StrPath, member_to_extract: StrPath, target_path: StrPath
) -> None:
    """Extracts a single member from a compressed archive.

    Supports .zip and all .tar.* formats handled by `decompress_tar`.
    Extraction is performed into a temporary directory, and the desired member is
    then moved to its final destination.

    Args:
        compressed_archive: Path to the archive file.
        member_to_extract: The path of the file or directory inside the archive
            to extract.
        target_path: The final path for the extracted member.

    Raises:
        KeyError: If the specified member does not exist in the archive.
    """
    input_path = Path(compressed_archive)
    target = Path(target_path)
    member_path = Path(member_to_extract)

    if target.exists():
        logger.info("%s already exists. Extraction skipped.", target)
        return

    logger.info("Extracting %s from %s...", member_path, input_path)

    magic = Magic.from_file(input_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        if magic in (Magic.ZIP, Magic.ZIP_E, Magic.ZIP_S):
            with zipfile.ZipFile(input_path, "r") as zip_ref:
                # ZipFile.extract requires a string path
                try:
                    zip_ref.extract(str(member_path), tmpdir)
                except KeyError as e:
                    raise KeyError(f"Could not find '{member_path}' in the archive") from e
        else:
            try:
                decompress_tar(input_path, tmpdir, str(member_path))
            except (OSError, FileNotFoundError) as e:
                if isinstance(e, FileNotFoundError) or "Not found in archive" in str(e):
                    raise KeyError(f"Could not find '{member_path}' in the archive") from e
                raise  # pragma: no cover

        extracted_file = tmpdir / member_path
        extracted_file.rename(target)

    logger.info("Extracted %s to %s.", member_path, target)
