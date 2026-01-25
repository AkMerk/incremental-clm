"""Data structures and configurations for the IFT pipeline."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import NoReturn, TypeAlias

from typing_extensions import override

from ift.constants import CHEMBL
from ift.dstruct import (
    BetweenZeroAndOne,
    Char,
    PositiveFloat,
    PositiveFloatPlusZero,
    PositiveInt,
    PositiveIntPlusMinusOne,
    PositiveIntPlusZero,
    Struct,
)
from ift.utils import has_whitespace


class TargetInfo(Struct):
    """Insertions in the SQL queries."""

    like: str | list[str] | None = None
    """The `LIKE` condition. Multiple values are joined with 'OR'."""
    notlike: str | list[str] | None = None
    """The `NOT LIKE` condition. Multiple values are joined with 'OR'."""


Targets: TypeAlias = dict[str, TargetInfo]
"""Dictionary with target:target info pairs."""


class Split(Struct):
    """The settings for the data split."""

    train: BetweenZeroAndOne
    """The training split."""
    val: BetweenZeroAndOne
    """The validation split."""

    def __post_init__(self) -> None:
        """Validate that the sum of train and val is less than 1."""
        if self.train + self.val > 1:
            raise ValueError("Train and val must sum to less than 1")


class Fingerprint(Struct):
    """The settings for the fingerprint."""

    radius: PositiveInt
    """The radius of the fingerprint."""
    n_bits: PositiveInt
    """The number of bits in the fingerprint."""
    cutoff: BetweenZeroAndOne
    """The cutoff for the fingerprint."""


class Data(Struct):
    """The data preparation configuration."""

    # targets: list[str] # noqa: ERA001
    # """The targets to train on."""
    molwt_cutoff: PositiveFloat
    """The molecular weight cutoff."""
    sample_size: PositiveInt
    """The sample size for the tests."""
    top_n: PositiveInt
    """The top N compounds to consider."""
    split: Split
    """The settings for the data splitting."""
    fp: Fingerprint
    """The settings for the used fingerprint."""


class Dropout(Struct):
    """Dropout rates for different model types."""

    non_randomized: float
    randomized: float


class Model(Struct, kw_only=True):
    """Configuration for the model."""

    token_separator: str | None = None
    """Separator for the vocab string. Optional."""
    vocab_str: str | None = None
    """A string of tokens separated by the chosen separator.
    Either this or vocab mandatory."""
    vocab: list[str] = []  # noqa: RUF012
    """The vocabulary for the model. Each element is a token.
    Either this or vocab string mandatory."""
    start: Char
    """The start character for the sequences."""
    end: Char
    """The end character for the sequences."""
    pad: Char
    """The padding character for the sequences."""

    dims: int
    """The dimensionality of the embeddings."""

    units: dict[int, list[int]]
    """The number of neurons for each LSTM layer."""
    dropout: Dropout
    """The dropout rate for each LSTM layer."""

    max_len: PositiveInt
    """The maximum length of the sequences."""

    def _verify(self) -> None:
        """Verifies no duplicates or empty token in vocabulary."""
        if len(self.vocab) != len(set(self.vocab)):
            raise ValueError("Duplicate tokens in vocabulary")
        if has_whitespace("".join(self.vocab)):
            raise ValueError("Whitespace in vocabulary")
        if not all(x for x in self.vocab):
            raise ValueError("Empty token in vocabulary")

    def __post_init__(self) -> None:
        """Validate either vocab or vocab_str is set."""

        def _raise_both() -> NoReturn:
            raise ValueError("Vocab and vocab string provided")

        if self.vocab:
            if self.vocab_str:
                _raise_both()
            return self._verify()

        if self.vocab_str:
            if self.vocab:
                _raise_both()

            if not self.token_separator:
                raise ValueError("No separator provided")

            self.vocab = self.vocab_str.split(self.token_separator)
            self.vocab_str = None
            return self._verify()
        raise ValueError("Neither vocab or vocab string provided")

    @property
    def vocab_size(self) -> int:
        """Number of tokens in the vocabulary."""
        return len(self.vocab)


class EarlyStopping(Struct):
    """The settings for the early stopping."""

    patience: PositiveInt
    """The patience for early stopping."""
    min_delta: PositiveFloatPlusZero
    """The minimum delta for early stopping."""
    min_epoch: PositiveIntPlusMinusOne
    """The minimum number of epochs to wait before stopping."""


class ReduceLROnPlateau(Struct):
    """The settings for reducing the learning rate."""

    patience: PositiveIntPlusZero
    """The patience for reducing the learning rate."""
    factor: PositiveFloatPlusZero
    """The factor for reducing the learning rate."""
    min_lr_factor: PositiveFloatPlusZero
    """The minimum learning rate factor."""
    min_delta: PositiveFloatPlusZero
    """The minimum delta for reducing the learning rate."""


class Training(Struct):
    """Settings for the naive model pretraining."""

    epochs: PositiveInt
    """The number of epochs."""
    random_epochs: PositiveInt
    """The number of epochs for random training."""
    batch_size: PositiveInt
    """The batch size."""

    learning_rate: PositiveFloatPlusZero
    """The learning rate."""

    early_stopping: EarlyStopping
    """The settings for the early stopping."""
    reduce_lr_on_plateau: ReduceLROnPlateau
    """The settings for reducing the learning rate."""


class Final(Struct):
    """Settings for the final application."""

    sample_size: int
    """Number of SMILES to sample for each repetition."""
    top_all_size: int
    """Number of top SMILES to keep for the all model."""


class Settings(Struct, rename="upper", kw_only=True):
    """The full configuration."""

    data: Data
    """Date retrievel, filtering, splitting."""
    model: Model
    """Model configuration."""
    pretraining: Training
    """Naive pretraining configuration."""
    finetuning: Training
    """Incremental fine-tuning configuration"""
    final: Final
    """Settings for the final application."""
    targets: Targets
    """All defined targets for data retrieval."""

    def __post_init__(self) -> None:
        if CHEMBL in self.targets:
            raise ValueError("Don't name a target 'chembl'")
        if len({t.lower() for t in self.targets}) != len(self.targets):
            raise ValueError("Target names must be unique (case insensitive).")


def get_assets_root() -> Path:
    """Get the root path of the assets directory."""
    return Path(__file__).parent / "_assets"


class SplittingMethod(str, Enum):
    """Available splitting methods for the dataset."""

    VALUES = "values"
    """Split by values (equal-sized)"""
    FOCUSED = "focused"
    """Split by focused values (from largest to smallest)"""
    RANDOM = "random"
    """Random split"""
    SCAFFOLDS = "scaffolds"
    """Split by scaffolds
    (first Murcko scaffolds, then full smis strings)"""
    ALL = "all"
    """Use all"""
    HOLDOUT = "holdout"
    """Only use holdout"""

    @override
    def __str__(self) -> str:
        """Returns the value of the enum."""
        return self.value


class RunSettings(Struct, omit_defaults=True):
    """Settings for training data."""

    series: str
    """Series to use"""
    split: SplittingMethod
    """Splitting method"""
    n_boxes: PositiveInt
    """Number of boxes"""
    train_size: BetweenZeroAndOne
    """Fraction of data in training set"""
    holdout_frac: BetweenZeroAndOne
    """Fraction of data in holdout set"""
    rep: PositiveIntPlusMinusOne
    """Repetition index."""
    sample_size: PositiveInt
    """Sampling size"""
    augmentation: PositiveIntPlusMinusOne
    """Augmentation. Defaults to 0. 0 or 1 is canonical training,
    2 or more is augmented training.
    -1 is random training but overwritten by FinetuningSettings.random.
    """
    last_only: bool
    """Use only the last step during training."""
    layers: int
    """Number of layers"""
    _settings: Settings | None = None
    """Makes the overall settings easily passable."""

    def __post_init__(self) -> None:
        """Post initialization to set augmentation to 0 if 1."""
        # 0 and 1 is both canonical training
        if self.augmentation == 1:
            self.augmentation = 0

    @property
    def random(self) -> bool:
        """Is randomized training activated."""
        return self.augmentation == -1

    @property
    def settings(self) -> Settings:
        """Makes the overall settings easily passable."""
        if self._settings is None:
            raise ValueError("Settings not set")
        return self._settings


__all__ = [
    "Data",
    "EarlyStopping",
    "Final",
    "Fingerprint",
    "Model",
    "ReduceLROnPlateau",
    "Settings",
    "Split",
    "TargetInfo",
    "Targets",
    "Training",
    "get_assets_root",
]
