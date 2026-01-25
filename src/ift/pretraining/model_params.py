"""Data structures for model parameters and training paths."""

from __future__ import annotations

from pathlib import Path  # noqa: TC003
from typing import TYPE_CHECKING

import msgspec

from ift.backend.model import ExtendedModel
from ift.constants import CHEMBL
from ift.dstruct import PositiveIntPlusMinusOne, Struct
from ift.setup import Model  # noqa: TC001

if TYPE_CHECKING:
    from collections.abc import Iterator


class ModelParams(Struct):
    """The settings for the model."""

    workspace: Path
    """The workspace path."""
    model: Model
    """The model configuration."""
    target: str
    """The target name. Name "chembl" is reserved."""
    layers: int
    """The number of layers."""
    augmentation: PositiveIntPlusMinusOne
    """The augmentation factor."""
    _paths: tuple[Path, Path, Path] | None = None
    """Cached paths."""
    _extended: ExtendedModel | None = None
    """Cached extended model."""

    @property
    def extended(self) -> ExtendedModel:
        """Returns an ExtendedModel object."""
        if not self._extended:
            self._extended = msgspec.convert(self.model, ExtendedModel, from_attributes=True)
        return self._extended

    def __post_init__(self) -> None:
        """Sets the augmentation to 0 if it is 1."""
        if self.augmentation == 1:
            self.augmentation = 0

    @property
    def random(self) -> bool:
        """Whether the model is random."""
        return self.augmentation == -1

    @property
    def output(self) -> Path:
        """Output path for the model."""
        target = self.target or CHEMBL

        return self.workspace / f"pretraining/{self.layers}l/x{self.augmentation}/{target}"

    @property
    def train(self) -> Path:
        """The training path."""
        if self._paths is None:
            self._paths = self._build_paths()
        return self._paths[0]

    @property
    def val(self) -> Path:
        """The validation path."""
        if self._paths is None:
            self._paths = self._build_paths()
        return self._paths[1]

    @property
    def test(self) -> Path:
        """The test path."""
        if self._paths is None:
            self._paths = self._build_paths()
        return self._paths[2]

    def __iter__(self) -> Iterator[Path]:
        """Iterate over the train, val and test sets."""
        if self._paths is None:
            self._paths = self._build_paths()
        return iter(self._paths)

    def _build_paths(self) -> tuple[Path, Path, Path]:
        """Build the training data."""
        target = self.target or CHEMBL
        aug = self.augmentation
        if aug not in {-1, 0, 1}:
            stem = f"data/training/{target}/{'{name}'}_x{aug}.txt"
        else:
            stem = f"data/training/{target}/{'{name}'}.txt"

        return tuple(  # type: ignore[return-value]
            self.workspace / stem.format(name=name) for name in ("train", "val", "test")
        )


__all__ = ["ModelParams"]
