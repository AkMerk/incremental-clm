"""Provides `Struct` as base class for all structs."""

from __future__ import annotations

import base64
import logging
import pickle
from pathlib import Path
from types import GenericAlias
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Protocol, TypeGuard, TypeVar, final

import msgspec
import numpy as np

if TYPE_CHECKING:
    from typing_extensions import Self

    from ift._types import StrPath


logger = logging.getLogger(__package__)

T = TypeVar("T")


class Initializable(Protocol):
    """Class that can be initialized with an single argument."""

    def __init__(self, obj: Any) -> None:
        """Initialize the object."""


InitializableT = TypeVar("InitializableT", bound=Initializable)


def _is_dict_with_str_keys(obj: Any) -> TypeGuard[dict[str, Any]]:
    """Check if an object is a dictionary with string keys."""
    if not isinstance(obj, dict):
        return False

    return all(isinstance(key, str) for key in obj)


PositiveInt = Annotated[int, msgspec.Meta(gt=0)]
BetweenZeroAndOne = Annotated[float, msgspec.Meta(ge=0, le=1)]
PositiveIntPlusZero = Annotated[int, msgspec.Meta(ge=0)]
PositiveIntPlusMinusOne = Annotated[int, msgspec.Meta(ge=-1)]
PositiveFloat = Annotated[float, msgspec.Meta(ge=1)]
PositiveFloatPlusZero = Annotated[float, msgspec.Meta(ge=0)]
Char = Annotated[str, msgspec.Meta(max_length=1, min_length=1)]


class Struct(msgspec.Struct, forbid_unknown_fields=True):
    """Base class for all structs.

    This class provides convenient methods for loading and dumping data
    from/to files and dictionaries. It also supports custom encoding/decoding hooks
    for specific types like Path, Chem.Mol, and numpy.ndarray.
    """

    NO_INIT: ClassVar[set[str]] = set()
    """The names of the fields that must not be initialized. Defaults to empty set."""
    EXCLUDE: ClassVar[set[str]] = set()
    """The names of the fields that should be excluded from the dump.
    Defaults to empty set."""

    @staticmethod
    def _enc_b64_data(obj: bytes) -> str:
        """Encode base64 data."""
        return base64.b64encode(obj).decode("utf-8")

    @staticmethod
    def _dec_b64_data(obj_type: type[InitializableT], obj: Any) -> InitializableT:
        """Decode base64 data."""
        if isinstance(obj, obj_type):
            return obj
        byte_data = base64.b64decode(obj)
        return obj_type(byte_data)

    @staticmethod
    def dec_hook(obj_type: type | GenericAlias, obj: Any) -> Any:
        """Decode hook for msgspec.

        Specific hooks for `Path` and `Chem.Mol`

        Args:
            obj_type: The type of the object
            obj: The object to decode

        Returns:
            The object with the correct type
        """
        from rdkit import Chem
        from rdkit.Chem import DataStructs

        if isinstance(obj_type, GenericAlias):
            if obj_type.__origin__ == np.ndarray:
                if isinstance(obj, np.ndarray):
                    return obj
                if not isinstance(obj, str):
                    raise ValueError("Invalid data for numpy array")
                dtype, shape_str, data = obj.split(":", 2)
                # remove surrounding brackets, commas and whitespace
                shape_str = shape_str.strip(" \n\t,()")
                dims = shape_str.split(",") if shape_str else []
                shape = tuple(int(dim) for dim in dims)

                return np.frombuffer(base64.b64decode(data), dtype=dtype).reshape(shape)
            raise NotImplementedError(f"decoding hook not implemented for type {obj_type}")

        if issubclass(obj_type, np.generic):
            return obj_type(obj)

        if issubclass(obj_type, Path):
            return Path(obj)

        if issubclass(obj_type, Chem.Mol):
            # If the mol object is stored as Mol object
            # and not as binary string in the pickle file
            return Struct._dec_b64_data(Chem.Mol, obj)

        if issubclass(obj_type, DataStructs.ExplicitBitVect):
            return Struct._dec_b64_data(DataStructs.ExplicitBitVect, obj)

        raise NotImplementedError(f"decoding hook not implemented for type {obj_type}")

    @staticmethod
    def enc_hook(obj: Any) -> Any:
        """Encode hook for msgspec.

        Specific hooks for `Path`, `Chem.Mol` and `numpy.generic`.

        Args:
            obj: The object to encode
        """
        from rdkit import Chem
        from rdkit.Chem import DataStructs

        if isinstance(obj, np.ndarray):
            return f"{obj.dtype}:{obj.shape}:" + Struct._enc_b64_data(obj.tobytes())

        if isinstance(obj, np.generic):
            return obj.item()

        if isinstance(obj, Chem.Mol):
            return Struct._enc_b64_data(obj.ToBinary())

        if isinstance(obj, Path):
            return str(obj)

        if isinstance(obj, DataStructs.ExplicitBitVect):
            return Struct._enc_b64_data(obj.ToBinary())

        raise NotImplementedError(f"encoding hook not implemented for type {type(obj)}")

    @final
    @classmethod
    def read(cls, path: StrPath) -> Any:
        """Read data from a file.

        Supports .toml, .json (or .log), and .pkl files.

        Args:
            path: The path to the file

        Returns:
            The data read from the file
        """
        path = Path(path)
        content = path.read_bytes()

        suffix = path.suffix

        if suffix == ".toml":
            data = msgspec.toml.decode(content)
        elif suffix in {".json", ".log"}:
            data = msgspec.json.decode(content)
        elif suffix == ".pkl":
            data = pickle.loads(content)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

        return data

    @final
    @classmethod
    def load(cls, path: StrPath) -> Self:
        """Load a struct from a file.

        Supports .toml, .json (or .log), and .pkl files.
        Has to be a dictionary.

        Args:
            path: The path to the file

        Returns:
            The loaded struct
        """
        data = cls.read(path)

        if not _is_dict_with_str_keys(data):
            raise ValueError("Data has to be a dictionary with string keys")

        return cls.loads(data)

    @final
    @classmethod
    def loads(cls, data: dict[str, Any]) -> Self:
        """Load a struct from a dictionary.

        Args:
            data: The dictionary

        Returns:
            The loaded struct
        """
        for key in cls.NO_INIT or {}:
            data.pop(key)
        return msgspec.convert(data, cls, strict=False, dec_hook=cls.dec_hook)

    @final
    def dumps(self) -> dict[str, Any]:
        """Dump the struct to a dictionary.

        Returns:
            The dumped dictionary
        """
        data: dict[str, Any] = msgspec.to_builtins(self, enc_hook=self.enc_hook)

        for key in self.EXCLUDE or {}:
            data.pop(key)

        return data

    @final
    def dump(self, path: StrPath) -> None:
        """Dump the struct to a file.

        Supports .toml, .json (or .log), and .pkl files.

        Args:
            path: The path to the file
        """
        data = self.dumps()

        self.write(data, path)

    @final
    def write(self, data: Any, path: StrPath) -> None:
        """Write data to a file.

        Supports .toml, .json (or .log), and .pkl files.

        Args:
            data: The data to write
            path: The path to the file
        """
        path = Path(path)
        suffix = path.suffix

        if suffix == ".toml":
            content = msgspec.toml.encode(data)
        elif suffix in {".json", ".log"}:
            content = msgspec.json.encode(data)
        elif suffix == ".pkl":
            content = pickle.dumps(data)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

        path.write_bytes(content)

    @final
    @classmethod
    def convert(cls, obj: Any) -> Self:
        """Convert an object to a struct with `DEC_HOOK`.

        Uses `msgspec.convert` with `from_attributes=True`.

        Args:
            obj: The object to convert

        Returns:
            The converted struct
        """
        return msgspec.convert(obj, cls, from_attributes=True, dec_hook=cls.dec_hook)

    @classmethod
    def build(cls, path: StrPath, *args: Any, **kwargs: Any) -> Self:
        """Build a struct from a file with more flexibility.

        Args:
            path: The path to the file
            *args: Additional arguments, if implemented in subclasses
            **kwargs: Additional keyword arguments, if implemented in subclasses

        Returns:
            The built struct
        """
        del args, kwargs  # unused, maybe for implementations in subclasses

        data = cls.read(path)
        try:
            return cls.builds(data)
        except (KeyError, ValueError) as e:
            logger.exception("Error while building from %s", data)
            raise msgspec.ValidationError(f"Error while building struct: {e}") from e

    @classmethod
    def builds(cls, data: Any, *args: Any, **kwargs: Any) -> Self:
        """Build a struct from a python object with more flexibility.

        Args:
            data: The python object
            *args: Additional arguments, if implemented in subclasses
            **kwargs: Additional keyword arguments, if implemented in subclasses

        Returns:
            The built struct
        """
        del args, kwargs  # unused, maybe for implementations in subclasses
        logger.warning("Using default builds method (alias for loads)")

        return cls.loads(data)

    def save(self, path: StrPath, *args: Any, **kwargs: Any) -> None:
        """Save the struct to a file with more flexibility.

        Args:
            path: The path to the file
            *args: Additional arguments, if implemented in subclasses
            **kwargs: Additional keyword arguments, if implemented in subclasses
        """
        del args, kwargs  # unused, maybe for implementations in subclasses

        data = self.saves()
        self.write(data, path)

    def saves(self, *args: Any, **kwargs: Any) -> Any:
        """Dump the struct to a dictionary with more flexibility.

        Returns:
            The dumped dictionary
            *args: Additional arguments, if implemented in subclasses
            **kwargs: Additional keyword arguments, if implemented in subclasses
        """
        del args, kwargs  # unused, maybe for implementations in subclasses
        logger.warning("Using default saves method (alias for dumps)")
        return self.dumps()


__all__ = [
    "BetweenZeroAndOne",
    "Char",
    "PositiveFloat",
    "PositiveFloatPlusZero",
    "PositiveInt",
    "PositiveIntPlusMinusOne",
    "PositiveIntPlusZero",
    "Struct",
]
