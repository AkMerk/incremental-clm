"""Command line interface for the IFT package."""

from __future__ import annotations

import logging
import textwrap

from ift.download import download_cli
from ift.external.simple_io import add_colored_handler
from ift.final_application import final_cli
from ift.incremental.main import all_cli, eval_cli, sample_cli, score_cli, setup_cli, train_cli
from ift.preparation import filter_cli, init_cli
from ift.pretraining import eval_pretraining_cli, pretrain_cli
from ift.sar import sar_cli


def _configure_logging() -> None:
    """Configures logging level of this and external packages."""
    logging.basicConfig(level=logging.DEBUG)
    add_colored_handler(mode="clear")
    logging.getLogger("tensorflow").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("pydot").setLevel(logging.WARNING)
    logging.getLogger("h5py").setLevel(logging.WARNING)
    logging.getLogger("fakeredis").setLevel(logging.INFO)
    logging.getLogger("urllib3").setLevel(logging.INFO)
    logging.getLogger("asyncio").setLevel(logging.INFO)
    logging.getLogger("ift.external.simple_dl").setLevel(logging.INFO)
    logging.getLogger("ift.external.simple_io.extract").setLevel(logging.WARNING)


logger = logging.getLogger(__package__)


def cli() -> int:
    """Command line interface for the IFT package."""
    import doctyper

    _configure_logging()

    pretrain = doctyper.SlimTyper(
        help=textwrap.dedent("""\
    Create a CLM using ChEMBL data. Filters out ligands of specified targets.

    Test suite calculates distribution statistics
    on each epoch for evaluation for best epoch.

    Use `ift pretrain train` to pretrain the naive model.
    Use `ift pretrain test` to test the naive model.
    """)
    )
    pretrain.command("train")(pretrain_cli)
    pretrain.command("eval")(eval_pretraining_cli)

    run = doctyper.SlimTyper(
        help=textwrap.dedent("""\
    Runs the IFT pipeline.

    Either run `ift run all` or use the steps individually:
    1. `ift run train` to train the model in steps.
    2. `ift run sample` to sample the data.
    3. `ift run eval` to evaluate the model.
    """)
    )
    run.command("all")(all_cli)
    run.command("train")(train_cli)
    run.command("sample")(sample_cli)
    run.command("eval")(eval_cli)

    app = doctyper.SlimTyper(
        help=textwrap.dedent("""\
    Prepares data from databases for training.

    This function serves as a central entry point for data preparation tasks.
    It dispatches commands to different submodules based on the provided
    `prepare_command` argument.

    1.  `init`: Initializes the directory structure using `ift init`.
    2.  `download`: Downloads databases from ChEMBL and BindingDB
        using `ift download`.
    3.  `prepare`: Extracts data from ChEMBL and filters out unwanted ligands
        using `ift prepare`.
    4.  `sar`: Extracts suitable Structure-Activity Relationship (SAR) series
        using `ift sar`.
    """)
    )
    app.command("init")(init_cli)
    app.command("download")(download_cli)
    app.command("prepare")(filter_cli)
    app.add_typer(pretrain, name="pretrain")
    app.command("sar")(sar_cli)
    app.command("setup")(setup_cli)
    app.add_typer(run, name="run")
    app.command("score")(score_cli)
    app.command("final")(final_cli)
    app()

    return 0


__all__ = ["cli"]

if __name__ == "__main__":
    raise SystemExit(cli())
