"""Functions for training and setting up the naive models."""

from __future__ import annotations

import json
import logging
from functools import partial
from typing import TYPE_CHECKING

import msgspec
import numpy as np

from ift.backend.model import ExtendedModel, Model
from ift.external.chem_tools.randomized import augment_smis, randomize_many
from ift.external.simple_io import read_lines, write_lines
from ift.pretraining.model_params import ModelParams
from ift.utils import skip_if_exists

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import tensorflow as tf

    from ift._types import StrPath
    from ift.setup import Training

logger = logging.getLogger(__package__)


def get_build_funcs(
    model: Model, layers: int, random: bool, ts: Training
) -> tuple[
    Callable[[Path], list[tf.keras.callbacks.ModelCheckpoint]],
    Callable[[], tf.keras.Model],
    Callable[[], tf.keras.optimizers.Optimizer],
]:
    """Creates functions for model building, optimization, and checkpointing.

    Args:
        model: The model configuration.
        layers: Number of LSTM layers.
        random: Use randomized SMILES.
        ts: Training parameters.

    Returns:
        Tuple of functions for callbacks, model building, and optimization.
    """
    from ift.external.lstm_clm.clm.utils import build_adam_optimizer, build_model_cp

    model = msgspec.convert(model, ExtendedModel, from_attributes=True)

    def _create_cbs(models_path: StrPath) -> list[tf.keras.callbacks.ModelCheckpoint]:
        """Returns callbacks with specified checkpoint path."""
        return [
            build_model_cp(models_path),
            build_model_cp(models_path, "best.h5", best_only=True, weights_only=False),
        ]

    return (
        _create_cbs,
        partial(model.build_model, random, layers),
        partial(build_adam_optimizer, ts.learning_rate),
    )


def get_training_data(model: ModelParams, n_jobs: int) -> None:
    """Prepares and optionally augments training data.

    Args:
        model: Model parameters.
        n_jobs: Number of parallel jobs for augmentation.

    Raises:
        ValueError: If model is not set in parameters.
    """
    # If augmentation is 0 or 1, we return the original data
    if model.augmentation in {-1, 0, 1}:
        return

    # Data for no augmentation
    model_x0 = ModelParams(model.workspace, model.model, model.target, model.layers, 0)

    @skip_if_exists
    def _augment_data(save_path: StrPath, orig_path: StrPath) -> None:
        """Augments data if augmentation is set."""
        logger.info("Augmenting %s to %s", orig_path, save_path)
        aug_smis = augment_smis(read_lines(orig_path), model.augmentation, n_jobs=n_jobs, verbose=1)
        write_lines(save_path, aug_smis)

    for save_path, orig_path in zip(model, model_x0, strict=True):
        _augment_data(save_path, orig_path)


def get_decay_and_early_stopping(
    ts: Training, random: bool
) -> tuple[tf.keras.callbacks.ReduceLROnPlateau | None, tf.keras.callbacks.Callback, int]:
    """Returns the learning rate decay, early stopping, and number of epochs.

    Args:
        ts: Training settings.
        random: Whether to use random mode.

    Returns:
        A tuple containing decay, early stopping, and number of epochs.
    """
    import tensorflow as tf

    if random:
        # For random mode, use a window-based early stopping
        early_stopping = None
        decay: tf.keras.callbacks.ReduceLROnPlateau | None = None
        epochs = ts.random_epochs
    else:
        # For non-random mode, use minimum epoch early stopping and learning rate decay
        es = ts.early_stopping
        red_lr = ts.reduce_lr_on_plateau
        early_stopping = tf.keras.callbacks.EarlyStopping(
            patience=es.patience, min_delta=es.min_delta, start_from_epoch=es.min_epoch
        )
        decay = tf.keras.callbacks.ReduceLROnPlateau(
            patience=red_lr.patience,
            factor=red_lr.factor,
            min_lr=ts.learning_rate * red_lr.min_lr_factor,
            min_delta=red_lr.min_delta,
        )
        epochs = ts.epochs

    return decay, early_stopping, epochs


def pretrain_model(
    model: ModelParams,
    ts: Training,
    max_len: int,
    n_jobs: int,
    multi_gpu: bool = False,
    verbose: int = 0,
) -> None:
    """Trains a naive model.

    Args:
        model: The model parameters.
        ts: The training settings.
        max_len: Max sequence length.
        n_jobs: Number of parallel jobs to use for training.
        multi_gpu: Whether to use multiple GPUs. Defaults to False.
        verbose: Verbosity level. Defaults to 0.
    """
    import tensorflow as tf

    from ift.external.lstm_clm.clm import Trainer, VocabMultinomialCLM

    models_path = model.output / "models"
    models_path.mkdir(exist_ok=True)

    get_training_data(model, n_jobs)

    # Build the vocab with the defaults in Model plus the set max length
    vocab = model.extended.build_vocab(max_len)

    decay, early_stopping, epochs = get_decay_and_early_stopping(ts, model.random)

    cp = tf.keras.callbacks.ModelCheckpoint(str(models_path / "last.h5"))

    if (model.output / ".finished").exists():
        logger.info("Model %s marked as finished", model.output)
        return

    create_cbs, own_build_model, own_build_opt = get_build_funcs(
        model.model, model.layers, model.random, ts
    )

    # Initialize the model, strategy, and checkpoint
    tf_model, strategy = Trainer.init(
        own_build_model,
        own_build_opt,
        multi_gpu,  # , cp
    )

    logger.info("Loading data from %s", model.train)

    # Prepare the training and validation datasets
    train_ds, val_ds = Trainer.build(
        read_lines(model.train),
        read_lines(model.val),
        vocab,
        randomize_many,
        epochs=epochs,
        just_shuffle=not model.random,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # Create the CLM (Conditional Language Model) with the TensorFlow model
    clm = VocabMultinomialCLM(tf_model, max_len, vocab=vocab)

    # Set up callbacks for training
    callbacks = Trainer.callbacks(
        clm, train_ds, val_ds, cp, calc_jsd=model.random, decay=decay, early_stopping=early_stopping
    )
    callbacks = [*callbacks[:2], *create_cbs(models_path), *callbacks[2:]]

    # Train the model
    history = Trainer.fit(tf_model, train_ds, val_ds, epochs, ts.batch_size, callbacks, strategy)
    # make the history json dumpable
    history_dict = {k: np.array(v).tolist() for k, v in history.history.items()}
    (models_path / "history.json").write_text(json.dumps(history_dict, indent=4))


__all__ = ["get_build_funcs", "get_decay_and_early_stopping", "get_training_data", "pretrain_model"]
