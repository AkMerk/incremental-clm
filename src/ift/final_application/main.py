"""Command Line Interface for the final application of the IFT pipeline."""

from __future__ import annotations

import logging
from pathlib import Path  # noqa: TC003
from typing import TYPE_CHECKING

from ift._types import TrainRun
from ift.backend.model import load_model
from ift.constants import DEFAULT_N_JOBS, DEFAULT_REPS
from ift.download import get_files
from ift.external.simple_io import read_lines, write_lines
from ift.final_application.final_utils import (
    _unpack_data,
    actual_filter,
    build_variants,
    calculate_naive_perplexities,
    calculate_perplexities,
    sample_smis,
)
from ift.incremental.configuration import Configuration
from ift.incremental.train import get_train_names, train_missing
from ift.setup import Settings
from ift.utils import get_workspace

if TYPE_CHECKING:
    from collections.abc import Generator

    from ift._types import StrPath
    from ift.external.lstm_clm.clm import VocabMultinomialCLM

logger = logging.getLogger(__name__)


def final_cli(  # noqa: PLR0915
    tag: str,
    pretrained_model: Path,
    naive_perp_threshold: float,
    output_name: str,
    filter_smis: Path | None = None,
    n_jobs: int = DEFAULT_N_JOBS,
    reps: int = DEFAULT_REPS,
    verbose: bool = False,
) -> None:
    """Execute the training and evaluation pipeline without the holdout set.

    This function orchestrates the following steps:
    1. Loads the configuration and checks for the minimum number of datasets.
    3. Trains the models multiple times as specified by `reps`.
    4. Samples a specified number of SMILES strings for each repetition.
    5. Combines valid and invalid SMILES into a single DataFrame and generates variants.
    6. Calculates the mean perplexity using the naive model.
    7. Computes perplexities for the variants using fine-tuned models.
    8. Filters the samples based on perplexity and saves the results.

    Args:
        tag: Run tag.
        pretrained_model: Path to the naive model weights.
        naive_perp_threshold: Threshold for naive perplexity filtering.
        output_name: Name of the output file.
        filter_smis: Path to the file containing the SMILES strings to filter as a last step.
        n_jobs: Number of parallel jobs to run.
        reps: Number of repetitions for training.
        verbose: Verbosity level for logging.

    Raises:
        ValueError: If less than two datasets are available for training.
    """
    import polars as pl

    workspace = get_workspace()
    settings = Settings.load(workspace / "settings.toml")
    max_len = settings.model.max_len

    ##################################################################
    # test if configuration is loadable, and build bl and best confs
    run_dir = workspace / "runs" / tag
    conf = Configuration.build(run_dir)
    train_set = {x.smi for x in _unpack_data(conf)}

    ##################################################################

    ##################################################################
    # train the models `reps` times
    conf = Configuration.build(run_dir)
    train_runs = [TrainRun(str(ix)) for ix in range(reps)]
    for tr in train_runs:
        train_names = get_train_names(conf, tr, final=True)
        train_missing(conf, tr, train_names, pretrained_model, n_jobs, verbose)
    ##################################################################

    ##################################################################
    # sample `sample_size` smiles for each repetition
    # stored in `{base_dir}/raw_samples_{rep}.csv`
    def clm_gen(weights_path: StrPath) -> Generator[VocabMultinomialCLM]:
        """Thus we do not load the model when the sampling is skipped."""
        yield load_model(
            conf.run.layers, max_len, False, weights_path, "skip", model_conf=settings.model
        )

    logger.info("Sampling smiles for %s", run_dir.name)

    final = Configuration.build(run_dir).train_names[-1]

    for rep in range(reps):
        logger.info("Starting sampling for repetition %d", rep)

        raw_samples_path = run_dir / f"raw_samples_{rep}.csv"

        # load the correct model
        weights_path = f"{run_dir}/runs/{rep}/models/{final}.h5"

        sample_smis(raw_samples_path, clm_gen(weights_path), settings.final.sample_size, n_jobs)
    ##################################################################

    ##################################################################
    # Initialize temporary directory
    (workspace / "finals").mkdir(exist_ok=True)
    save_dir = workspace / "finals" / tag
    save_dir.mkdir(exist_ok=True)

    variants_path = save_dir / "variants.csv.zst"
    ##################################################################

    ##################################################################
    # combine all valid and invalid smiles into a single dataframe
    # and calculate 10 variants for each valid SMILES string
    # stored in `variants_path`
    all_valids: list[str] = []
    all_invalids: list[str] = []
    for rep in range(reps):
        raw_df = pl.read_csv(run_dir / f"raw_samples_{rep}.csv")
        all_valids.extend(raw_df.filter(pl.col("is_valid"))["smiles"])
        all_invalids.extend(raw_df.filter(~pl.col("is_valid"))["smiles"])

    logger.info("Building variants...")

    build_variants(variants_path, all_valids, all_invalids, n_jobs, verbose)
    ##################################################################

    ##################################################################
    # calculate the mean perplexity using the naive model
    clm = load_model(2, 140, False, pretrained_model, "skip", model_conf=settings.model)

    logger.info("Calculate naive perplexities")
    naive_perp = calculate_naive_perplexities(pretrained_model, variants_path, clm, verbose)
    ##################################################################

    ##################################################################
    # calculate the perplexities using the fine-tuned models for
    # the variants
    # stored in `{base_dir}/calculated_samples_{rep}.csv`
    all_variants = pl.read_csv(variants_path)

    logger.info("Calculating perplexities for %s", run_dir.name)

    final = Configuration.build(run_dir).train_names[-1]

    for rep in range(reps):
        logger.info("Starting perplexity calculation for %d", rep)

        raw_path = run_dir / f"raw_samples_{rep}.csv"
        calc_path = run_dir / f"calculated_samples_{rep}.csv"

        # load the correct model
        weights_path = f"{run_dir}/runs/{rep}/models/{final}.h5"
        clm = load_model(
            conf.run.layers, max_len, False, weights_path, "skip", model_conf=settings.model
        )

        calculate_perplexities(calc_path, raw_path, naive_perp, all_variants, clm, verbose)
    ##################################################################

    ##################################################################
    # filter the samples
    # stored in `{base_dir}/filtered_samples.csv`

    files = get_files()
    if not files.chembl_compounds or not files.surechembl_compounds:
        raise FileNotFoundError("ChEMBL and SureChembl downloads not found")

    logger.info("Filtering results for %s", run_dir.name)
    run_dfs = [pl.read_csv(run_dir / f"calculated_samples_{rep}.csv") for rep in range(reps)]

    save_path = run_dir / "filtered_samples.csv"

    top_all = None if filter_smis is None else set(read_lines(filter_smis))

    actual_filter(
        save_path,
        run_dfs,
        train_set,
        naive_perp_threshold,
        files.chembl_compounds,
        files.surechembl_compounds,
        n_jobs,
        top_all=top_all,
    )

    final_df = pl.read_csv(save_path)
    # set nan values to empty string
    # only keep the non-filtered SMILES
    final_df = final_df.with_columns(pl.col("states").fill_null("")).filter(pl.col("states") == "")

    top_100 = set(final_df.sort("perplexity").head(settings.final.top_all_size)["smiles"])

    # write the top 100 to a file
    write_lines(save_dir / output_name, list(top_100))
    ##################################################################


__all__ = ["final_cli"]
