"""Modules for the incremental training and evaluation workflow."""

from __future__ import annotations

from ift.incremental import configuration, data, evaluate, log, main, sample, score, split, train
from ift.incremental.main import all_cli, eval_cli, score_cli, setup_cli, train_cli

__all__ = [
    "all_cli",
    "collect_cli",
    "configuration",
    "data",
    "eval_cli",
    "evaluate",
    "log",
    "main",
    "sample",
    "sample_cli",
    "score",
    "score_cli",
    "setup_cli",
    "split",
    "train",
    "train_cli",
]
