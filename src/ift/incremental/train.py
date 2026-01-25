"""Functions for incremental training and model management."""

from __future__ import annotations

import logging
import time
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ift.backend.model import load_model
from ift.backend.train import fit
from ift.constants import HOLDOUT
from ift.incremental.data import split_train_data
from ift.setup import SplittingMethod

if TYPE_CHECKING:
    import tensorflow as tf

    from ift._types import StrPath, TrainName, TrainRun
    from ift.external.lstm_clm.clm import VocabMultinomialCLM
    from ift.incremental.configuration import Configuration

logger = logging.getLogger(__package__)


class Weights(str, Enum):
    """Special weights during training.

    Attributes:
        PRETRAINED_MODEL: Use the pretrained model weights
        NO_CHANGE: Use already loaded weights
    """

    PRETRAINED_MODEL = "-1"
    NO_CHANGE = "0"


def get_weights_path(
    weights: StrPath | Weights, last_saved: StrPath | None, pretrained_model: StrPath | None
) -> Path:
    """Loads the weights.

    - If weights is `Weights.PRETRAINED_MODEL`, load the pretrained model.
    - If weights is `Weights.NO_CHANGE`, do nothing, keep the current model.
    - If weights is a path, load the model from the path.
      If the path is the same as last_saved, do nothing.

    Args:
        weights: Weights to use or special values.
        last_saved: Last saved weights or None otherwise.
        pretrained_model: Path to the pretrained model.

    Returns:
         Path to load the weights from.

    Raises:
        ValueError: If `Weights.NAIVE_MODEL` is chosen and `pretrained_model` is None.
        ValueError: If `Weights.NO_CHANGE` is chosen and `last_saved` is None.
    """
    # we keep the loaded weights
    if weights == last_saved:
        weights = Weights.NO_CHANGE

    # we load the pretrained model
    if weights == Weights.PRETRAINED_MODEL:
        real_weights = pretrained_model
        if real_weights is None:
            raise ValueError("No pretrained model found")

    elif weights == Weights.NO_CHANGE:
        # Already loaded
        if last_saved is None:
            raise ValueError("Must load model first")

        return Path(last_saved)

    else:
        # if a new path is provided, we use that
        real_weights = weights

    return Path(real_weights)


def save_model(
    clm: VocabMultinomialCLM,
    history: tf.keras.callbacks.History,
    model_path: StrPath,
    history_path: StrPath,
) -> Path:
    """Saves the model and history.

    Args:
        clm: Model.
        history: Keras History.
        model_path: Path to the model.
        history_path: Path to the history.

    Returns:
        Path to the model.
    """
    from ift.external.lstm_clm.clm.utils import plot_history

    model_path = Path(model_path)

    opt_path = model_path.with_suffix(".opt")

    clm.save_weights(model_path)

    clm.save_optim(opt_path)

    if history_path is not None:
        fig = plot_history(history)
        fig.savefig(history_path)

    # to use it later as last_saved
    return Path(model_path)


def get_train_names(
    conf: Configuration, train_run: TrainRun, final: bool = False
) -> list[TrainName]:
    """Checks which train names are open for training.

    Args:
        conf: Configuration
        train_run: Train run
        final: If train also on the last train set. Defaults to False

    Returns:
       An empty list if the model is already trained, else the train names
    """
    run = conf.run

    train_names = conf.train_names
    final_name = train_names[-1]

    models_dir = conf.run_dir / "runs" / train_run / "models"

    if (models_dir / f"{final_name}.h5").exists():
        logger.info("Training finished for %s in %s, skipping", train_run, conf.run_dir)
        return []

    if run.last_only:
        if len(train_names) == 1 or (
            len(train_names) == 2 and train_names[-1] == HOLDOUT  # noqa: PLR2004
        ):
            raise ValueError("Cannot use last set with only one set or one set plus holdout")
        train_names = [train_names[-2]]
    elif run.split in {SplittingMethod.ALL, SplittingMethod.HOLDOUT}:
        logger.info("Training only on final model")
        train_names = [final_name]
    elif not final:
        train_names = conf.train_names[:-1]  # skip holdout

    return train_names


def _init_run(conf: Configuration, train_run: TrainRun) -> None:
    """Creates models and history directories for a training run."""
    runs_dir = conf.run_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
    train_dir = runs_dir / train_run
    train_dir.mkdir(exist_ok=True)
    models_dir = train_dir / "models"
    models_dir.mkdir(exist_ok=True)
    history_dir = train_dir / "history"
    history_dir.mkdir(exist_ok=True)


def train_missing(
    conf: Configuration,
    train_run: TrainRun,
    train_names: list[TrainName],
    pretrained_model_path: StrPath,
    n_jobs: int,
    verbose: int = 0,
) -> None:
    """Trains the model for a single train run on a list of train names.

    Skips already trained models.

    Args:
        conf: Configuration
        train_run: Train run
        train_names: List of train names to train
        pretrained_model_path: Path to the pretrained model
        n_jobs: Number of parallel jobs
        verbose: Verbosity level.
    """
    run = conf.run
    settings = run.settings
    ft = settings.finetuning
    max_len = settings.model.max_len

    # create directories
    _init_run(conf, train_run)

    logger.info("Training %s in %s", train_run, conf.run_dir)

    clm: VocabMultinomialCLM | None = None
    last_saved: StrPath | None = None

    for train_name in train_names:
        # if last_saved: we saved a previous step
        # if ft.last_only: we load the pretrained model anyways
        use_pretrained_model = run.last_only or not last_saved

        models_dir = conf.run_dir / "runs" / train_run / "models"
        history_dir = conf.run_dir / "runs" / train_run / "history"

        save_path = models_dir / f"{train_name}.h5"

        if save_path.exists() and save_path.with_suffix(".opt").exists():
            last_saved = save_path
            logger.info("Model %s already trained, skipping", train_name)
            continue

        if run.last_only:
            logger.info("Using last_only")

        t0 = time.perf_counter()

        real_weights = get_weights_path(
            Weights.PRETRAINED_MODEL if use_pretrained_model else Weights.NO_CHANGE,
            last_saved,
            pretrained_model_path,
        )

        compile_model: Literal["new", "load"] = "new" if use_pretrained_model else "load"

        clm = load_model(
            run.layers,
            max_len,
            run.random,
            real_weights,
            compile_model=compile_model,
            learning_rate=ft.learning_rate,
            model_conf=settings.model,
        )

        history = fit(
            clm, *split_train_data(conf.data[train_name], conf.run.train_size), run, n_jobs, verbose
        )

        ## save model with history
        last_saved = save_model(clm, history, save_path, history_dir / f"{train_name}.png")

        t1 = time.perf_counter()

        logger.info("Training %s done in %.2f s", train_name, t1 - t0)
