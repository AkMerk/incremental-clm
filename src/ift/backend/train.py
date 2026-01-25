"""Training functions for ift."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from typing_extensions import override

from ift.backend.smis import StoredSmi, augment_stored_smis
from ift.external.chem_tools.randomized import randomize_many

if TYPE_CHECKING:
    import types
    from collections.abc import Sequence

    import tensorflow as tf

    from ift._types import Float32Array, Int32Array, StrPath
    from ift.external.lstm_clm.clm import VocabMultinomialCLM
    from ift.external.lstm_clm.clm.randomized import BuiltRandomizedDataset
    from ift.setup import ReduceLROnPlateau, RunSettings


logger = logging.getLogger(__package__)

KEEP_MODELS = False


class NonTemporaryDirectory(tempfile.TemporaryDirectory[str]):
    """Create and return a NON! temporary directory."""

    @classmethod
    def _cleanup(cls, name: str, warn_message: str, ignore_errors: bool = False) -> None:
        del ignore_errors  # unused
        logger.warning("Overwriting cleanup ::: Original warning for %s: %s", name, warn_message)

    @override
    def cleanup(self) -> None:
        """Do nothing!"""
        logger.warning("Not cleaning up: %s", self.name)


class DirectoryContext:
    """Context manager which either creates a temporary or non-temporary directory."""

    def __init__(self, keep: bool = False) -> None:
        """Initialize a directory context manager."""
        self.keep = keep
        self._td: NonTemporaryDirectory | tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> str:
        self._td = NonTemporaryDirectory() if self.keep else tempfile.TemporaryDirectory()
        return self._td.name

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        if not self._td:
            raise ValueError("No (Non-)Temporary Directory opened!")
        self._td.__exit__(exc_type, exc_value, traceback)


def encode(
    clm: VocabMultinomialCLM, train: Sequence[StoredSmi], test: Sequence[StoredSmi]
) -> tuple[Int32Array, Int32Array, Int32Array, Int32Array]:
    """Encodes the data with the model's vocabulary.

    Uses the model's vocabulary to encode the data.
    The input is the sequence without the last token,
    the output is the sequence without the first token.

    Args:
        clm: Model to encode with.
        train: Training data.
        test: Testing data.

    Returns:
        A tuple with train_x, train_y, test_x, test_y,
        all encoded using the model's vocab.
    """
    train_encoded = clm.vocab.encode([x.smi for x in train])
    train_x, train_y = train_encoded[:, :-1], train_encoded[:, 1:]
    test_encoded = clm.vocab.encode([x.smi for x in test])
    test_x, test_y = test_encoded[:, :-1], test_encoded[:, 1:]

    return train_x, train_y, test_x, test_y


def basic_fine_tune(
    clm: VocabMultinomialCLM,
    train: Sequence[StoredSmi],
    test: Sequence[StoredSmi],
    epochs: int,
    min_epoch: int,
    learning_rate: float,
    lrr: ReduceLROnPlateau,
    batch_size: int,
    verbose: int = 0,
) -> tf.keras.callbacks.History:
    """Fits the model on the given data using canonical training.

    Uses EarlyStopping and ReduceLROnPlateau callbacks.

    Args:
        clm: Model to fit.
        train: Train data.
        test: Test data.
        epochs: Number of epochs.
        min_epoch: Best epoch
        learning_rate: Learning rate.
        lrr: Learning rate reducer.
        batch_size: Batch size.
        verbose: Verbosity level. Defaults to 0.

    Returns:
        Keras history object.
    """
    import tensorflow as tf

    callbacks: list[tf.keras.callbacks.Callback] = []

    if min_epoch > -1:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                min_delta=0.001, patience=20, restore_best_weights=True, start_from_epoch=min_epoch
            )
        )

    if lrr.patience > -1:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                factor=lrr.factor,
                patience=lrr.patience,
                min_lr=learning_rate * lrr.min_lr_factor,
                min_delta=lrr.min_delta,
            )
        )

    train_x, train_y, test_x, test_y = encode(clm, train, test)

    return clm.model.fit(
        train_x,
        train_y,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(test_x, test_y),
        callbacks=callbacks,
        verbose=verbose,
    )


def _moving_average(a: Sequence[float] | Float32Array, n: int = 10) -> Float32Array:
    """Calculates the moving average of an array.

    Args:
        a: Array to calculate the moving average of.
        n: Window size. Defaults to 10.

    Returns:
        The moving average of the array.
    """
    return np.convolve(a, np.ones(n) / n, "valid").astype(np.float32)


def _load_model(path: StrPath) -> tf.keras.Model:
    """Loads the model including config from h5 file."""
    import tensorflow as tf

    return tf.keras.models.load_model(path)


def random_fine_tune(
    clm: VocabMultinomialCLM,
    train: Sequence[StoredSmi],
    test: Sequence[StoredSmi],
    epochs: int,
    min_epoch: int,
    batch_size: int,
    n_jobs: int,
    verbose: int = 0,
) -> tf.keras.callbacks.History:
    """Fits the model on the given data using random training.

    Args:
        clm: Model to fit.
        train: Train data.
        test: Test data.
        epochs: Number of epochs.
        min_epoch: Best epoch
        batch_size: Batch size.
        n_jobs: Number of parallel jobs to use for processing.
        verbose: Verbosity level. Defaults to 0.

    Returns:
        Keras history object.
    """
    import tensorflow as tf

    from ift.external.lstm_clm.clm.randomized import RandomizedDataset

    def _get_built_ds(smis: Sequence[StoredSmi]) -> BuiltRandomizedDataset:
        """Build the dataset from `StoredSmi`."""
        ds = RandomizedDataset(
            [x.smi for x in smis], clm.vocab, randomize_many, n_jobs=n_jobs, verbose=verbose
        )

        return ds.build_dataset(batch_size)

    train_ds = _get_built_ds(train)
    val_ds = _get_built_ds(test)

    # create a temporary directory to save the models
    with DirectoryContext(keep=KEEP_MODELS) as tmpdir:
        cp = tf.keras.callbacks.ModelCheckpoint(tmpdir + "/{epoch:03d}.h5")
        callbacks = [cp]

        # train the model
        history: tf.keras.callbacks.History = clm.model.fit(
            train_ds.dataset,
            epochs=epochs,
            steps_per_epoch=train_ds.steps,
            validation_data=val_ds.dataset,
            validation_steps=val_ds.steps,
            callbacks=callbacks,
            verbose=verbose,
        )

        # find the best epoch
        val_loss: list[float] = history.history["val_loss"]

        logger.debug("Full smoothed best epoch: %d", np.argmin(_moving_average(val_loss)) + 1)
        smoothed_val_loss = _moving_average(val_loss[:100])
        smoothed_best_epoch = np.argmin(smoothed_val_loss) + 1

        if min_epoch < 0:
            reset_to = smoothed_best_epoch
        else:
            safe_min_epoch = min(min_epoch, len(val_loss))
            reset_to = max(smoothed_best_epoch, safe_min_epoch)  # type: ignore[arg-type]

        logger.debug("Resetting to epoch %d", reset_to)

        # reset the model to the best epoch
        clm.model = _load_model(f"{tmpdir}/{reset_to:03d}.h5")

        # discard optimizer, save weights only
        if KEEP_MODELS:
            for model_path in Path(tmpdir).glob("*.h5"):
                clm.model.load_weights(model_path)
                clm.model.save_weights(model_path)

            logger.warning("Temporary directory stored to: %s", tmpdir)

    return history


def fit(
    clm: VocabMultinomialCLM,
    train: Sequence[StoredSmi],
    test: Sequence[StoredSmi],
    run: RunSettings,
    n_jobs: int,
    verbose: int = 0,
) -> tf.keras.callbacks.History:
    """Finetunes the model on the given data.

    Uses EarlyStopping and ReduceLRonPlateau callbacks (if not random training).

    Args:
        clm: Model to finetune.
        train: Train data.
        test: Test data.
        run: Run settings with the overall settings.
        n_jobs: Number of jobs.
        verbose: verbosity level. Defaults to 0.

    Returns:
        Keras history object.
    """
    ft = run.settings.finetuning
    min_epoch = ft.early_stopping.min_epoch

    # start random training
    if run.random:
        return random_fine_tune(
            clm, train, test, ft.random_epochs, min_epoch, ft.batch_size, n_jobs, verbose
        )

    # if augmentation is set, augment the data
    if run.augmentation > 2:  # noqa: PLR2004
        train = augment_stored_smis(train, run.augmentation, n_jobs, verbose)
        test = augment_stored_smis(test, run.augmentation, n_jobs, verbose)

    # start canonical training
    return basic_fine_tune(
        clm,
        train,
        test,
        ft.epochs,
        min_epoch,
        ft.learning_rate,
        ft.reduce_lr_on_plateau,
        ft.batch_size,
        verbose,
    )


__all__ = ["basic_fine_tune", "encode", "fit", "random_fine_tune"]
