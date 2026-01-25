"""Build and load a Keras model.

Usage:
    >>> from ift.backend.model import load_model, DEFAULT_MODEL
    >>> clm = load_model(2, "weights.h5", 100, 0.001, True, DEFAULT_MODEL)
    >>> clm.model.summary()
    ...
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import msgspec

from ift.setup import Model, Settings, get_assets_root

if TYPE_CHECKING:
    from collections.abc import Sequence

    import tensorflow as tf

    from ift._types import StrPath
    from ift.external.lstm_clm.clm import VocabMultinomialCLM
    from ift.external.lstm_clm.vocab import Vocabulary

logger = logging.getLogger(__package__)

_DEFAULT_SETTINGS = Settings.load(get_assets_root() / "settings.toml")
DEFAULT_MODEL = _DEFAULT_SETTINGS.model
"""Model instance with the default configuration."""


def build_model(units: Sequence[int], vocab_size: int, dims: int, dropout: float) -> tf.keras.Model:
    """Builds a Keras LSTM model.

    Layers:
        - Embedding (`vocab_size`, `dims`)
        - BatchNormalization
        - *LSTM (`units` with `dropout`)
        - BatchNormalization
        - TimeDistributed(Dense(`vocab_size`, softmax))

    Args:
        units: Number of neurons per layer.
        vocab_size: Size of the vocabulary.
        dims: Size of the input embedding.
        dropout: Factor of the LSTM dropout.

    Returns:
        The built model.
    """
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.Embedding(vocab_size, dims),
            tf.keras.layers.BatchNormalization(),
            *[tf.keras.layers.LSTM(u, dropout=dropout, return_sequences=True) for u in units],
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.TimeDistributed(
                tf.keras.layers.Dense(vocab_size, activation="softmax")
            ),
        ]
    )


class MemoryGrowth:
    """Provides a method to allow memory growth for TensorFlow."""

    allowed: bool = False
    """If memory growth has already been allowed."""

    @classmethod
    def allow(cls) -> None:
        """Runs allow_memory_growth if not already allowed."""
        from ift.external.lstm_clm.clm.utils import allow_memory_growth

        if not cls.allowed:
            logger.debug("Allowing memory growth")
            allow_memory_growth()
            cls.allowed = True


class ExtendedModel(Model):
    """Extends the base Model class with model building methods."""

    def build_vocab(self, max_len: int) -> Vocabulary:
        """Build a vocabulary with a maximum length.

        Args:
            max_len: The maximum length of the sequences.

        Returns:
            The built vocabulary.
        """
        from ift.external.lstm_clm.vocab import Vocabulary

        return Vocabulary(
            self.vocab,
            max_len,
            self.pad,
            self.start,
            self.end,
            unk=None,
            right_pad=True,
            only_two_char_tokens=True,
            assert_length=False,
        )

    def build_model(self, random: bool, layers: int) -> tf.keras.Model:
        """Builds a Keras LSTM model."""
        return build_model(
            self.units[layers],
            self.vocab_size,
            self.dims,
            self.dropout.randomized if random else self.dropout.non_randomized,
        )


def load_model(
    layers: int,
    max_len: int,
    random: bool,
    weights: StrPath,
    compile_model: Literal["new", "load", "skip"] = "skip",
    learning_rate: float | None = None,
    model_conf: Model = DEFAULT_MODEL,
) -> VocabMultinomialCLM:
    """Loads a chemical language model (CLM).

    Loads the model from the given weights file with the batch normalization
    layers frozen. The number of layers in the model must match the given layers.
    The maximum length can be different, but it is suggested to use the same.
    If `compile_model` is `new`, the model is compiled with an Adam optimizer
    and the given learning rate.
    If `compile_model` is `load`, the optimizer is loaded from {weights_path}.opt.
    If `compile_model` is `skip`, the model is loaded without compilation.

    Args:
        layers: The number of LSTM layers in the model.
        max_len: The maximum length of the input sequences.
        random: Whether to use random dropout.
        weights: The path to the weights file.
        compile_model: Whether to compile the model,
            load the optimizer from file or skip compilation.
        learning_rate: The learning rate for the optimizer
            (required if compile_model is "new").
        model_conf: The model configuration. Defaults to `DEFAULT_MODEL`.

    Returns:
        The loaded model.

    Raises:
        ValueError: If learning_rate is not set when compile_model is 'new'
        ValueError: If an invalid `compile_model` value is provided.
        FileNotFoundError: If the optimizer weights file is not found.
    """
    from ift.external.lstm_clm.clm import VocabMultinomialCLM
    from ift.external.lstm_clm.clm.utils import build_adam_optimizer, freeze_batch_norm

    MemoryGrowth.allow()

    model_conf = msgspec.convert(model_conf, ExtendedModel, from_attributes=True)

    vocab = model_conf.build_vocab(max_len)
    model = model_conf.build_model(random, layers)
    clm = VocabMultinomialCLM.from_vocab(model, vocab)

    # set the batch normalization layers to non-trainable
    freeze_batch_norm(clm.model)

    # load the weights
    clm.load_weights(weights)

    # don't add an optimizer
    if compile_model == "skip":
        return clm

    if compile_model == "new":
        if learning_rate is None:
            raise ValueError("Learning rate must be set for compile_model='new'")
        # create a new optimizer
        opt = build_adam_optimizer(learning_rate)
        clm.model.compile(loss="sparse_categorical_crossentropy", optimizer=opt)
        return clm

    if compile_model == "load":
        opt_path = Path(weights).with_suffix(".opt")

        try:
            clm.load_optim(opt_path, loss="sparse_categorical_crossentropy", shape=(max_len + 1,))
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Optimizer weights not found at {opt_path}") from e

        return clm

    raise ValueError(f"Invalid compile_model: {compile_model}")


__all__ = ["DEFAULT_MODEL", "MemoryGrowth", "Model", "load_model"]
