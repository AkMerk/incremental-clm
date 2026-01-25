"""Functions to download, verify, and process files from URLs.

This module provides a high-level API for managing complex download tasks.
It orchestrates a multi-step process that includes parallel downloading,
checksum verification with caching, automatic extraction of archives, and
post-processing of downloaded files.

The main components are:
- DownloadInfo: A dataclass to configure a single download task, including
  URL, expected hash, and extraction/processing steps.
- download_files: The primary function that executes a list of DownloadInfo
  tasks.

Example:
    >>> from pathlib import Path
    >>> from pydl import DownloadInfo, download_files
    >>>
    >>> # Define a download task
    >>> my_download = DownloadInfo(
    >>>     target="final_data.csv.zst",
    >>>     url="http://example.com/data.zip",
    >>>     sha256="...",  # The expected SHA256 hash of data.zip
    >>>     extract="data.csv"
    >>> )
    >>>
    >>> # Execute the download
    >>> download_dir = Path("./downloads")
    >>> download_files([my_download], download_dir)
    >>>
    >>> print(f"File downloaded and processed at {download_dir / my_download.target}")

"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, TypeAlias, TypeVar

from tqdm import tqdm

from ift.external.simple_io import read_structured, write_structured

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, MutableSequence

    from pypdl.utils import FileValidator

__version__ = "0.1.1"

logger = logging.getLogger(__name__)

StrPath: TypeAlias = "str | os.PathLike[str]"

T = TypeVar("T")


class HashEntry(NamedTuple):
    """Represents a single entry in the hash cache.

    Attributes:
        url: The URL of the downloaded file.
        size: The size of the file in bytes.
        mtime: The last modification time (nanoseconds) of the file.
        sha256: The SHA256 checksum of the file, or -1 if invalid.
    """

    url: str
    size: int
    mtime: int
    sha256: str | Literal[-1]


class DownloadPaths(NamedTuple):
    """Contains the paths for a download task within the download directory.

    Attributes:
        dl: Path to the initially downloaded file.
        ex: Path to the extracted file after decompression/unarchiving.
        target: Path to the final, processed file.
    """

    dl: Path
    ex: Path
    target: Path


@dataclass
class DownloadInfo:
    """Encapsulates all information and state for a single file download task.

    This dataclass defines a complete download job, from the source URL to the
    final target file, including verification and processing steps.

    Attributes:
        target: File name of the final processed file.
        url: URL to download from.
        sha256: Expected SHA256 hash of the downloaded file for verification.
        file_name: File name to save the download as. If None, the name is
            inferred from the URL. Gzip files are unpacked automatically.
        extract: The specific member to extract from an archive (e.g., .zip,
            .tar.*). If None, no extraction from an archive is performed.
        retries: Number of retries to attempt if a download fails.
        segments: Number of parallel segments to use for downloading a single file.
        completed: A state flag indicating if the file has been successfully
            downloaded, extracted, and processed.
        callback: An optional function to call after extraction is complete. It
            receives the target path and the extracted path and is responsible
            for creating the final target file. If None, the extracted file is
            simply renamed to the target file.
        dl_file: The unique, hashed name of the downloaded file on disk. This is
            computed in __post_init__.
        ex_file: The unique, hashed name of the extracted file on disk. This is
            computed in __post_init__.
    """

    target: str
    url: str
    sha256: str
    file_name: str | None = None
    extract: str | None = None
    retries: int = 3
    segments: int = 1
    completed: bool = False
    callback: Callable[[Path, Path], None] | None = None
    dl_file: str = field(init=False)
    ex_file: str = field(init=False)

    def __post_init__(self) -> None:
        """Computes the internal download and extracted file names."""
        url_hash = hashlib.sha256(self.url.encode()).hexdigest()
        file_name = Path(self.file_name or self.url.split("/")[-1])
        self.dl_file = f"{file_name.name}.{url_hash}"
        if self.extract:
            self.ex_file = f"{self.extract.replace(os.sep, '__')}.{url_hash}"
        elif file_name.suffix in (".gz", ".zst"):
            self.ex_file = f"{file_name.with_suffix('').name}.{url_hash}"
        else:
            self.ex_file = self.dl_file

    def get_paths(self, download_dir: StrPath) -> DownloadPaths:
        """Constructs the full paths for the download, extracted, and target files.

        Args:
            download_dir: The base directory where files are stored.

        Returns:
            A DownloadPaths tuple with absolute paths.
        """
        download_dir = Path(download_dir)
        return DownloadPaths(
            download_dir / self.dl_file, download_dir / self.ex_file, download_dir / self.target
        )


class HashCache:
    """Manages a cache of file checksums to speed up verification.

    This class avoids re-calculating SHA256 hashes for large files that have
    not changed by storing a cache (`_cache.json`) in the download directory.
    The cache keys files by their URL, size, and modification time.

    Attributes:
        download_dir: The directory where downloads and the cache file are stored.
        cache_file: The path to the JSON cache file.
    """

    def __init__(self, download_dir: StrPath) -> None:
        """Initializes the HashCache, loading from an existing cache file if present."""
        self.download_dir = Path(download_dir)
        self.cache_file = self.download_dir / "_cache.json"
        if not self.cache_file.exists():
            self.cache_file.write_bytes(b"{}")
        self._cache = read_structured(self.cache_file, dict[str, HashEntry])
        self._changed = False

    def get_hash(self, dl: DownloadInfo) -> str | Literal[-1] | None:
        """Retrieves a cached SHA256 hash for a download if the file is unchanged.

        Args:
            dl: The DownloadInfo object for the file.

        Returns:
            The cached SHA256 hash, -1 if marked as invalid, or None if no
            valid cache entry exists.
        """
        dl_path = self.download_dir / dl.dl_file
        if not dl_path.exists():
            return None
        dl_stat = dl_path.stat()
        if entry := self._cache.get(dl.dl_file):
            # The sha256 field is ignored during comparison.
            comp_entry = entry._replace(sha256="")
            dl_entry = HashEntry(dl.url, dl_stat.st_size, dl_stat.st_mtime_ns, "")
            if dl_entry == comp_entry:
                return entry.sha256
        return None

    def set_hash(self, dl: DownloadInfo, sha256: str | Literal[-1]) -> None:
        """Stores a new hash value in the cache for a given download.

        Args:
            dl: The DownloadInfo object for the file.
            sha256: The new SHA256 hash to store, or -1 to mark as invalid.
        """
        dl_path = self.download_dir / dl.dl_file
        stat = dl_path.stat()
        self._cache[dl.dl_file] = HashEntry(dl.url, stat.st_size, stat.st_mtime_ns, sha256)
        self._changed = True

    def save(self) -> None:
        """Writes the cache to disk if it has been modified."""
        if self._changed:
            write_structured(self.cache_file, self._cache, indent=2)
            self._changed = False


def _verify_files(downloads: MutableSequence[DownloadInfo], download_dir: StrPath) -> None:
    """Internal helper to verify file checksums against their expected hashes."""
    from pypdl.utils import FileValidator

    download_dir = Path(download_dir)
    cache = HashCache(download_dir)

    non_completed = [dl for dl in downloads if not dl.completed]

    failed: list[str] = []
    for dl in tqdm(non_completed, desc="Verifying files"):
        validator = FileValidator(download_dir / dl.dl_file)
        sha256 = cache.get_hash(dl)
        if isinstance(sha256, str):
            # Use cached hash to avoid re-calculating.
            validator._cache["sha256"] = sha256  # noqa: SLF001
        else:
            # Calculate hash and update the cache.
            sha256 = validator.get_hash("sha256")
            cache.set_hash(dl, sha256)

        if not validator.validate_hash(dl.sha256, "sha256"):
            failed.append(dl.url)

    cache.save()

    if failed:
        raise ValueError(f"Failed to verify {len(failed)} file(s): {', '.join(failed)}")
    logger.info("Verified all %d files", len(non_completed))


def _download_files(
    downloads: MutableSequence[DownloadInfo],
    download_dir: StrPath,
    n_workers: int = 8,
    verify: bool = True,
) -> None:
    """Internal helper to download all files that are not already completed."""
    import pypdl

    download_dir = Path(download_dir)
    cache = HashCache(download_dir)

    # Identify files that need downloading.
    non_downloaded = {dl.url: dl for dl in downloads if not dl.completed and not cache.get_hash(dl)}

    if not non_downloaded:
        logger.info("No files to download")
        return

    downloader = pypdl.Pypdl(max_concurrent=n_workers, logger=logger, allow_reuse=False)

    tasks = [
        {
            "url": dl.url,
            "file_path": str(download_dir / dl.dl_file),
            "retries": dl.retries,
            "segments": dl.segments,
        }
        for dl in non_downloaded.values()
    ]

    logger.info("Downloading %d file(s)", len(non_downloaded))

    results = downloader.start(
        tasks=tasks, display=True, block=False, overwrite=False, hash_algorithms="sha256"
    )
    outputs: list[tuple[str, FileValidator]] = results.result()

    # Update cache with hashes calculated during download.
    for url, validator in outputs:
        # pypdl returns the hash; use it to populate the cache.
        sha256: str | Literal[-1] = str(validator._cache["sha256"]) if verify else -1  # noqa: SLF001
        dl = non_downloaded[url]
        cache.set_hash(dl, sha256)
    cache.save()

    if downloader.failed:
        raise ValueError(
            f"Failed to download {len(downloader.failed)} file(s): {downloader.failed}"
        )

    logger.info("Downloaded %d file(s)", len(non_downloaded))


def _extract_files(downloads: MutableSequence[DownloadInfo], download_dir: StrPath) -> None:
    """Internal helper to extract or decompress files and update their status."""
    from ift.external.simple_io import Magic, extract_archive, extract_file

    download_dir = Path(download_dir)
    non_completed = [dl for dl in downloads if not dl.completed]
    callbacks: list[tuple[Callable[[], None], Path, Path]] = []
    for dl in non_completed:
        dlp = dl.get_paths(download_dir)
        suffixes = dlp.dl.suffixes
        if ".zip" in suffixes or ".tar" in suffixes:
            if not dl.extract:
                logger.error("An extract attribute must be provided for archive: %s", dlp.dl)
                continue
            callbacks.append((partial(extract_archive, dlp.dl, dl.extract, dlp.ex), dlp.dl, dlp.ex))
        elif Magic.from_file(dlp.dl) in {Magic.ZST, Magic.GZ, Magic.BZ2, Magic.XZ}:
            callbacks.append((partial(extract_file, dlp.dl, dlp.ex), dlp.dl, dlp.ex))
        dl.completed = True

    for cb, dl_path, ex_path in tqdm(callbacks, desc="Extracting"):
        cb()
        # Clean up the original archive/compressed file after extraction.
        if ex_path != dl_path:
            dl_path.unlink(missing_ok=True)

    logger.info("Extracted %d files", len(callbacks))


def _finalize_files(downloads: MutableSequence[DownloadInfo], download_dir: StrPath) -> None:
    """Internal helper to process extracted files into their final target form."""
    for dl in downloads:
        dlp = dl.get_paths(download_dir)
        if dl.completed:
            if not dlp.target.exists():
                if dl.callback:
                    # Use a custom callback for complex processing.
                    dl.callback(dlp.target, dlp.ex)
                else:
                    # Default behavior is to rename the extracted file.
                    dlp.ex.rename(dlp.target)

            # Clean up intermediate files (dl, ex) if they are not the target.
            for pre_path in (dlp.ex, dlp.dl):
                if dlp.target.exists() and pre_path.absolute() != dlp.target.absolute():
                    pre_path.unlink(missing_ok=True)


def download_files(
    downloads: MutableSequence[DownloadInfo],
    download_dir: StrPath,
    verify: bool = True,
    n_workers: int = 8,
) -> MutableSequence[DownloadInfo]:
    """Orchestrates the download, verification, extraction, and finalization of files.

    This is the main entry point for the download pipeline. It manages the
    entire lifecycle of a set of download tasks, ensuring that files are
    retrieved correctly, processed as specified, and cleaned up afterward.

    Args:
        downloads: A list of `DownloadInfo` objects, each defining a file to
            download and process. URLs within this list must be unique.
        download_dir: The directory to store all downloaded, intermediate,
            and final files. It will be created if it does not exist.
        verify: If True, verifies the SHA256 checksum of each downloaded file
            against the `sha256` attribute in its `DownloadInfo`.
        n_workers: The number of concurrent worker threads to use for
            downloading files.

    Returns:
        The original list of `DownloadInfo` objects, with their 'completed'
        status updated to reflect the outcome of the process.

    Raises:
        ValueError: If duplicate URLs or target file paths are provided in the
            `downloads` list, or if any download or verification step fails.
    """
    download_dir = Path(download_dir)
    download_dir.mkdir(exist_ok=True)

    output_paths: list[Path] = []
    # Pre-flight checks and state initialization.
    for dl in downloads:
        dlp = dl.get_paths(download_dir)
        # If target or extracted file already exists, mark as completed.
        if dlp.target.exists() or dlp.ex.exists():
            dl.completed = True
        output_paths.extend(set(dlp))

    if len({dl.url for dl in downloads}) != len(downloads):
        raise ValueError("Duplicate URLs provided")
    if len(set(output_paths)) != len(output_paths):
        raise ValueError("Duplicate download paths provided")

    _download_files(downloads, download_dir, n_workers, verify)

    if verify:
        _verify_files(downloads, download_dir)
    else:
        logger.info("Skipped file verification")

    _extract_files(downloads, download_dir)
    _finalize_files(downloads, download_dir)

    return downloads


def single_column_to_csv_zst(
    output_path: StrPath, input_path: StrPath, column: str, sep: str = "\t"
) -> None:
    """Reads a file, selects a single column, and saves it as a compressed CSV.

    This function serves as an example of a custom `callback` for `DownloadInfo`.
    It supports reading from CSV, TSV, or Parquet files.

    Args:
        output_path: The path to save the final .csv.zst file.
        input_path: The path to the input file (e.g., the extracted file).
        column: The name of the column to select from the input data.
        sep: The separator to use when reading CSV-like files.

    Raises:
        ValueError: If the input file format is not supported or if there is
            an error reading the file with Polars.
    """
    import polars as pl

    from ift.external.simple_io import write_csv_compressed

    input_path = Path(input_path)
    try:
        if any(s in input_path.suffixes for s in (".csv", ".txt", ".tsv")):
            input_df = pl.read_csv(input_path, separator=sep)
        elif ".parquet" in input_path.suffixes:
            input_df = pl.read_parquet(input_path)
        else:
            raise ValueError(
                f"Unknown extraction extension for .csv.zst target: {input_path.suffix}"
            )
    except pl.exceptions.PolarsError as e:
        raise ValueError(f"Error reading {input_path}: {e}") from e
    input_df = input_df.select([column])
    write_csv_compressed(output_path, input_df)


def download_available(
    download_dir: StrPath, selected: Collection[T], available_downloads: Mapping[T, DownloadInfo]
) -> None:
    """Convenience wrapper to download a selection of pre-defined files.

    This function simplifies downloading by allowing the user to select from a
    pre-configured mapping of available downloads using arbitrary keys.

    The downloads are done in parallel, can be resumed if interrupted, and all
    intermediate files are deleted to minimize disk space usage.

    Args:
        download_dir: The directory to download the files to.
        selected: A collection of keys corresponding to the files to download.
        available_downloads: A mapping from keys to `DownloadInfo` objects that
            defines all possible files that can be downloaded.
    """
    download_dir = Path(download_dir)

    selected_set = set(selected)
    downloads: list[DownloadInfo] = []
    for key in selected_set:
        if key in available_downloads:
            downloads.append(available_downloads[key])
        else:
            logger.warning("Download key '%s' not found in available downloads. Skipping.", key)

    if downloads:
        download_files(downloads, download_dir)
