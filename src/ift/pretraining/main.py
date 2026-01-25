"""Command-line interface for training and testing naive models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from tqdm import tqdm

from ift.constants import DEFAULT_N_JOBS
from ift.external.simple_io import read_lines
from ift.pretraining.dist_data import build_distribution_data, get_distribution_data
from ift.pretraining.evaluate import build_eval_data, plot_eval_scores
from ift.pretraining.model_params import ModelParams
from ift.pretraining.train import pretrain_model
from ift.setup import Settings
from ift.utils import get_workspace

if TYPE_CHECKING:
    from ift._types import StrPath

logger = logging.getLogger(__package__)


def _get_params(
    workspace: StrPath, target: str, layers: int, augmentation: int
) -> tuple[Settings, ModelParams]:
    """Get settings and model params."""
    workspace = Path(workspace)
    settings = Settings.load(workspace / "settings.toml")
    model = ModelParams(workspace, settings.model, target, layers, augmentation)
    return settings, model


def pretrain_cli(
    target: str,
    layers: Literal["2", "3"],
    augmentation: Literal["-1", "0", "10"],
    n_jobs: int = DEFAULT_N_JOBS,
    multi_gpu: bool = True,
) -> None:
    """Train the naive model.

    Args:
        workspace: The path to the workspace directory.
        target: The target to train on.
        layers: The number of layers to train.
        augmentation: The number of augmentations to use.
        n_jobs: The number of jobs to run in parallel.
        multi_gpu: Whether to use multiple GPUs.
    """
    workspace = get_workspace()
    settings, model = _get_params(workspace, target, int(layers), int(augmentation))
    model.output.mkdir(parents=True, exist_ok=True)

    pretrain_model(model, settings.pretraining, settings.model.max_len, n_jobs, multi_gpu=multi_gpu)


def _init_test_dirs(model: ModelParams) -> None:
    """Initializes the directories for the test data."""
    comp_dir = model.workspace / "data/comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    test_dir = model.output / "scores"
    test_dir.mkdir(parents=True, exist_ok=True)


def eval_pretraining_cli(
    target: str,
    layers: Literal["2", "3"],
    augmentation: Literal["-1", "0", "10"],
    n_jobs: int = DEFAULT_N_JOBS,
) -> None:
    """Evaluate the pretraining.

    Args:
        target: The target to train on.
        layers: The number of layers to train.
        augmentation: The number of augmentations to use.
        n_jobs: The number of jobs to run in parallel.
    """
    workspace = get_workspace()
    settings, model = _get_params(workspace, target, int(layers), int(augmentation))
    params = settings.data
    _init_test_dirs(model)

    fp = params.fp
    sample_size = params.sample_size

    key, data_path, comp_path = get_distribution_data(model, target)

    build_distribution_data(comp_path, sample_size, fp.radius, fp.n_bits, data_path, key, n_jobs)

    # iterator over the specified target to sample and compare
    train_set = set(read_lines(model.train))

    model_paths = [
        x for x in (model.output / "models").glob("*.h5") if x.stem.isnumeric()
    ]  # skip best etc.
    for model_path in tqdm(model_paths):
        eval_score_filename = f"scores/{int(model_path.stem):03d}.pkl"
        eval_scores_path = model.output / eval_score_filename

        build_eval_data(
            eval_scores_path,
            model,
            settings.model,
            sample_size,
            fp.radius,
            fp.n_bits,
            train_set,
            model_path,
            n_jobs,
        )

    plot_eval_scores(model)


__all__ = ["eval_pretraining_cli", "pretrain_cli"]
