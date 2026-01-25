"""Identifies file types based on their "magic number" signature.

This module provides a `Magic` enum containing a comprehensive collection of
file signatures (the first few bytes of a file). It can be used to identify
a file's type by reading from a file path or an in-memory buffer.

Example:
    >>> from ift.external.simple_io import Magic
    >>>
    >>> # Identify a file from its path
    >>> file_type = Magic.from_file("my_archive.zip")
    >>> if file_type == Magic.ZIP:
    >>>     print("This is a ZIP file.")
    >>>
    >>> # Identify from an in-memory bytes buffer
    >>> with open("my_image.png", "rb") as f:
    >>>     buffer = f.read()
    >>>     file_type = Magic.from_buffer(buffer)
    >>>     if file_type == Magic.PNG:
    >>>         print("This is a PNG image.")
"""

from __future__ import annotations

import functools
import warnings
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar, get_args

from typing_extensions import Self

if TYPE_CHECKING:
    from ift.external.simple_io._types import BytesReader, StrPath

R = TypeVar("R")
E = TypeVar("E", bound=Enum)

Compression_T = Literal["zst", "gz", "bz2", "xz"]
DEFAULT_SUFFIXES: set[Compression_T] = set(get_args(Compression_T))
DEFAULT_LEVELS: dict[Compression_T | None, int | None] = {
    "zst": 7,
    "gz": 9,
    "bz2": 9,
    "xz": None,
    None: None,
}


class Magic(Enum):
    """An enumeration of file format magic numbers.

    This class stores file signatures as bytes and provides methods to detect
    the file type from a file or buffer. The detection mechanism is optimized
    by checking for longer, more specific signatures before shorter ones.

    The primary methods for use are `from_file()` and `from_buffer()`.
    """

    RPM = b"\xed\xab\xee\xdb"
    ZIP = b"\x50\x4b\x03\x04"
    ZIP_E = b"\x50\x4b\x05\x06"  # Empty ZIP
    ZIP_S = b"\x50\x4b\x07\x08"  # Spanned ZIP
    RAR_15 = b"\x52\x61\x72\x21\x1a\x07\x00"
    RAR_50 = b"\x52\x61\x72\x21\x1a\x07\x01\x00"
    TAR_1 = b"\x75\x73\x74\x61\x72\x00\x30\x30"
    TAR_2 = b"\x75\x73\x74\x61\x72\x20\x20\x00"
    SEVEN_Z = b"\x37\x7a\xbc\xaf\x27\x1c"
    LZH0 = b"\x2d\x6c\x68\x30\x2d"
    LZH5 = b"\x2d\x6c\x68\x35\x2d"
    CAB = b"\x4d\x53\x43\x46"
    DEB = b"\x21\x3c\x61\x72\x63\x68\x3e\x0a"
    XAR = b"\x78\x61\x72\x21"
    WIM = b"\x4d\x53\x57\x49\x4d\x00\x00\x00\xd0\x00\x00\x00\x00"
    PARQUET = b"\x50\x41\x52\x31"

    GZ = b"\x1f\x8b"
    BZ2 = b"\x42\x5a\x68"
    XZ = b"\xfd\x37\x7a\x58\x5a\x00"
    ZST = b"\x28\xb5\x2f\xfd"
    LZ4 = b"\x04\x22\x4d\x18"
    LZIP = b"\x4c\x5a\x49\x50"
    Z_LZW = b"\x1f\x9d"
    Z_LZH = b"\x1f\xa0"
    ZLIB_NO = b"\x78\x01"
    ZLIB_SPEED = b"\x78\x5e"
    ZLIB_DEF = b"\x78\x9c"
    ZLIB_BEST = b"\x78\xda"
    ZLIB_NO_D = b"\x78\x20"
    ZLIB_SPEED_D = b"\x78\x7d"
    ZLIB_DEF_D = b"\x78\xbb"
    ZLIB_BEST_D = b"\x78\xf9"
    LZFSE = b"\x62\x76\x78\x32"

    PDF = b"\x25\x50\x44\x46\x2d"
    DOC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # also xls, ppt, etc. (OLE Compound File)
    RTF = b"\x7b\x5c\x72\x74\x66\x31"
    PLIST = b"\x62\x70\x6c\x69\x73\x74"
    PS = b"\x25\x21\x50\x53"
    HLP = b"\x3f\x5f"
    UTF8 = b"\xef\xbb\xbf"
    UTF16_LE = b"\xff\xfe"
    UTF16_BE = b"\xfe\xff"
    UTF32_LE = b"\xff\xfe\x00\x00"
    UTF32_BE = b"\x00\x00\xfe\xff"

    PNG = b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a"
    GIF87 = b"\x47\x49\x46\x38\x37\x61"
    GIF89 = b"\x47\x49\x46\x38\x39\x61"
    TIFF_LE = b"\x49\x49\x2a\x00"
    TIFF_BE = b"\x4d\x4d\x00\x2a"
    BTIFF_LE = b"\x49\x49\x2b\x00"
    BTIFF_BE = b"\x4d\x4d\x00\x2b"
    BMP = b"\x42\x4d"
    PSD = b"\x38\x42\x50\x53"
    ICO = b"\x00\x00\x01\x00"
    ICNS = b"\x69\x63\x6e\x73"
    FLIF = b"\x46\x4c\x49\x46"
    HEIC = b"\x66\x74\x79\x70\x68\x65\x69\x63\x66\x74\x79\x70\x6d"
    # TODO(tihoph): Add more JPEG formats

    OGG = b"\x4f\x67\x67\x53"
    FLAC = b"\x66\x4c\x61\x43"
    MIDI = b"\x4d\x54\x68\x64"
    MKV = b"\x1a\x45\xdf\xa3"  # also webm
    MPG_2_P1 = b"\x47"  # also ts
    MPG_1_P1 = b"\x00\x00\x01\xba"  # also vob
    MPG_1V = b"\x00\x00\x01\xb3"
    MP4_ISO = b"\x66\x74\x79\x70\x69\x73\x6f\x6d"
    MP4_V = b"\x66\x74\x79\x70\x4d\x53\x4e\x56"
    T3GP = b"\x66\x74\x79\x70\x33\x67"
    ASF = b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c"
    MLV = b"\x4d\x4c\x56\x49"
    FLV = b"\x46\x4c\x56"

    ELF = b"\x7f\x45\x4c\x46"
    EXE_MZ = b"\x4d\x5a"
    EXE_ZM = b"\x5a\x4d"
    CLASS = b"\xca\xfe\xba\xbe"  # Java class
    WASM = b"\x00\x61\x73\x6d"
    LUAC = b"\x1b\x4c\x75\x61"
    SWF_C = b"\x43\x57\x53"
    SWF_F = b"\x46\x57\x53"

    SQLITE = b"\x53\x51\x4c\x69\x74\x65\x20\x66\x6f\x72\x6d\x61\x74\x20\x33\x00"
    ISO = b"\x43\x44\x30\x30\x31"
    DMG = b"\x6b\x6f\x6c\x79"
    VDI = b"\x3c\x3c\x3c\x20\x4f\x72\x61\x63\x6c\x65\x20\x56\x4d\x20\x56\x69\x72\x74\x75\x61\x6c\x42\x6f\x78\x20\x44\x69\x73\x6b\x20\x49\x6d\x61\x67\x65\x20\x3e\x3e\x3e"  # noqa: E501
    VHD = b"\x63\x6f\x6e\x65\x63\x74\x69\x78"
    VHDX = b"\x76\x68\x64\x78\x66\x69\x6c\x65"
    QCOW = b"\x51\x46\x49"

    TTF = b"\x00\x01\x00\x00\x00"
    WOFF = b"\x77\x4f\x46\x46"
    WOFF2 = b"\x77\x4f\x46\x32"

    H4 = b"\x0e\x03\x13\x01"  # Hierarchical Data Format 4
    H5 = b"\x89\x48\x44\x46\x0d\x0a\x1a\x0a"  # Hierarchical Data Format 5
    CRX = b"\x43\x72\x32\x34"  # Chrome Extension
    DAT = b"\x50\x4d\x4f\x43\x43\x4d\x4f\x43"
    ALIAS = b"\x62\x6f\x6f\x6b\x00\x00\x00\x00\x6d\x61\x72\x6b\x00\x00\x00\x00"
    BOOK = b"\x62\x6f\x6f\x6b"
    RS = b"\x52\x53\x56\x4b\x44\x41\x54\x41"
    WMF = b"\xd7\xcd\xc6\x9a"
    DUCK = b"\x44\x55\x43\x4b"

    @classmethod
    def from_file(cls, file: StrPath) -> Self | None:
        """Identifies the file type from a file path.

        Args:
            file: The path to the file.

        Returns:
            The matching `Magic` enum member, or None if no match is found.
        """
        with Path(file).open("rb") as f:
            return cls.from_buffer(f)

    @classmethod
    @functools.cache
    def _cached_magic(cls) -> tuple[dict[bytes, Self], int]:
        """Creates and caches a sorted dictionary of magic numbers."""
        unsorted_dict = {v.value: v for v in cls.__members__.values()}
        # Sort by length (desc) to check for more specific signatures first
        sorted_dict = dict(sorted(unsorted_dict.items(), key=lambda kv: len(kv[0]), reverse=True))
        max_len = len(next(iter(sorted_dict))) if sorted_dict else 0
        return sorted_dict, max_len

    @classmethod
    def from_buffer(cls, buffer: BytesReader) -> Self | None:
        """Identifies the file type from a readable bytes buffer.

        The buffer's current position is respected and will be restored after
        reading. A warning is issued if the buffer is not at position 0.

        Args:
            buffer: A file-like object opened in bytes mode that supports
                `tell()`, `read()`, and `seek()`.

        Returns:
            The matching `Magic` enum member, or None if no match is found.
        """
        pos = buffer.tell()
        if pos != 0:
            warnings.warn(
                f"Magic number is expected at the start of the buffer, not at position {pos}",
                stacklevel=2,
            )
        mapping, max_len = cls._cached_magic()
        content = buffer.read(max_len)
        buffer.seek(pos)  # Restore original position

        for magic, typ in mapping.items():
            if content.startswith(magic):
                return typ
        return None
