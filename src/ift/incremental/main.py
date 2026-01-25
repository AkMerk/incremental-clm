"""Command-line interface for the incremental training workflow."""

from __future__ import annotations

import logging
from pathlib import Path  # noqa: TC003
from typing import Literal, TypeVar

from ift._types import TrainRun
from ift.constants import DEFAULT_N_JOBS, DEFAULT_REPS, DEFAULT_SAMPLE_SIZE
from ift.incremental.configuration import Configuration, create_conf
from ift.incremental.evaluate import eval_final
from ift.incremental.log import read_all_sampled, save_evaluated
from ift.incremental.sample import sample_missing
from ift.incremental.score import score_cli
from ift.incremental.train import get_train_names, train_missing
from ift.setup import Settings, SplittingMethod
from ift.utils import get_workspace

logger = logging.getLogger(__package__)
T = TypeVar("T")


def setup_cli(  # noqa: PLR0913
    tag: str,
    series_path: Path,
    identifier: str,
    augmentation: Literal["-1", "0", "10"],
    split: SplittingMethod,
    n_boxes: int,
    layers: Literal["2", "3"],
    last_only: bool = False,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    rep: int = -1,
    holdout_frac: float = 0.25,
) -> None:
    """Creates a configuration file for a new IFT run.

    Args:
        workspace: Path to the workspace.
        tag: Tag of the new IFT run.
        series_path: Path to the series CSV file.
        identifier: Series identifier.
        augmentation: Augmentation level. -1 for random.
        split: Splitting method.
        n_boxes: Number of boxes.
        layers: Number of layers.
        last_only: If true, only trains with final step.
        sample_size: Sample size for training.
        rep: Repetition index for random splits.
        holdout_frac: Ratio of data to keep for the holdout set.
    """
    import polars as pl

    workspace = get_workspace()

    run_dir = workspace / "runs" / tag

    if run_dir.exists():
        print(f"{tag} already exists. Skipping creation.")  # noqa: T201
        return

    series_df = pl.read_csv(series_path)

    conf = create_conf(
        run_dir,
        series_df,
        identifier,
        split,
        n_boxes,
        holdout_frac,
        int(augmentation),
        int(layers),
        last_only,
        sample_size,
        rep,
    )
    (workspace / "runs").mkdir(exist_ok=True)
    run_dir.mkdir()
    conf.save()


def train_cli(
    tag: str, pretrained_model: Path, n_jobs: int = DEFAULT_N_JOBS, reps: int = DEFAULT_REPS
) -> None:
    """Trains a model `reps` times.

    Args:
        workspace: Path to workspace.
        tag: Run tag.
        pretrained_model: Path to the pretrained model weights.
        n_jobs: Number of parallel jobs to use.
        reps: Number of training repetitions.
    """
    workspace = get_workspace()
    conf = Configuration.build(workspace / "runs" / tag)

    trs = [TrainRun(str(ix)) for ix in range(reps)]

    for tr in trs:
        train_names = get_train_names(conf, tr, final=False)
        if not train_names:
            continue

        train_missing(conf, tr, train_names, pretrained_model, n_jobs, verbose=0)


def sample_cli(tag: str, n_jobs: int = DEFAULT_N_JOBS, reps: int = DEFAULT_REPS) -> None:
    """Samples molecules from fine-tuned models `reps` times.

    Args:
        workspace: Path to workspace.
        tag: Run tag.
        n_jobs: Number of parallel jobs to use.
        reps: Number of sampling repetitions.

    """
    workspace = get_workspace()
    conf = Configuration.build(workspace / "runs" / tag)
    settings = Settings.load(workspace / "settings.toml")
    sample_missing(conf, settings.model, reps, n_jobs, sample_models="final")


def eval_cli(
    tag: str,
    pretrained_model: Path | None = None,
    naive_perp_threshold: float | None = None,
    n_jobs: int = DEFAULT_N_JOBS,
) -> None:
    """Evaluates sampled molecules.

    Args:
        workspace: Path to workspace.
        tag: Run tag.
        pretrained_model: Path to the naive model weights.
        naive_perp_threshold: The threshold for the naive perplexity.
        n_jobs: The number of jobs to run in parallel.
    """
    workspace = get_workspace()
    conf = Configuration.build(workspace / "runs" / tag)
    settings = Settings.load(workspace / "settings.toml")

    # If evaluated.json exists, finish
    if conf.evaluated_path.exists():
        logger.info("Already evaluated %s", conf.run_dir)
        return

    # get the name of the last training step
    final_name, evaluable = conf.final_name

    # all or holdout splits can't be evaluated
    if not evaluable:
        logger.warning("Can't evaluate %s", conf.run_dir)
        return

    sampling_data = read_all_sampled(conf)

    evaluated = eval_final(
        conf,
        sampling_data,
        final_name,
        pretrained_model,
        naive_perp_threshold,
        n_jobs,
        settings.model,
    )

    save_evaluated(conf.evaluated_path, evaluated)


def all_cli(
    tag: str,
    pretrained_model: Path,
    naive_perp_threshold: float | None = None,
    n_jobs: int = DEFAULT_N_JOBS,
    reps: int = DEFAULT_REPS,
) -> None:
    """Runs the IFT pipeline for a given directory.

    Args:
        workspace: Path to workspace.
        tag: Run tag.
        pretrained_model: Path to the naive model weights.
        naive_perp_threshold: The threshold for the naive perplexity.
        n_jobs: The number of jobs to run in parallel.
        reps: Number of training repetitions.
    """
    workspace = get_workspace()
    conf = Configuration.build(workspace / "runs" / tag)

    if conf.evaluated_path.exists():
        logger.info("Run %s already finished", conf.run_dir)
        return

    train_cli(tag, pretrained_model, n_jobs, reps)
    sample_cli(tag, n_jobs, reps)
    eval_cli(tag, pretrained_model, naive_perp_threshold, n_jobs)


__all__ = ["all_cli", "eval_cli", "sample_cli", "score_cli", "setup_cli"]
