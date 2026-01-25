"""Functions for generating and evaluating test data for naive models."""

from __future__ import annotations

import logging
import pickle
from math import exp
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Literal, TypeVar

import msgspec
from tqdm import tqdm

from ift.backend.model import Model, load_model
from ift.backend.sample import get_processed_smis
from ift.backend.smis import GenSmi
from ift.pretraining.descs_stats import kl_div_score
from ift.pretraining.dist_data import compare_data, create_distribution_data, get_distribution_data
from ift.pretraining.dist_structs import DistributionData, Epoch, SampleInfo
from ift.utils import mols_from_smis, skip_if_exists, unpack_iterable

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from rdkit import Chem

    from ift._types import StrPath
    from ift.external.lstm_clm.clm import VocabMultinomialCLM
    from ift.pretraining.model_params import ModelParams

logger = logging.getLogger(__package__)

T = TypeVar("T")


def _get_sample_size(
    func: Callable[[list[T], list[GenSmi]], list[T]],
    ss_gen: Iterator[GenSmi],
    sample_size: int,
    existing: Sequence[T | GenSmi] | None = None,
) -> list[T]:
    """Retrieves at least `sample_size` elements after applying `func`.

    Args:
        func: A function to apply to the data.
        ss_gen: An iterator of GenSmi objects.
        sample_size: The desired sample size.
        existing: Optional existing data.

    Returns:
        A list of elements.

    Raises:
        ValueError: If the model cannot generate enough SMILES.
    """
    if existing:
        new = [x for x in existing if isinstance(x, GenSmi)]
        old: list[T] = [x for x in existing if not isinstance(x, GenSmi)]
        old = func(old, new)
    else:
        old = []

    # if enough data is provided return it
    if len(old) >= sample_size:
        return old

    # else get new data from the model and process it
    for _ in range(3):
        logger.debug(
            "Not enough data on the previous try (%d/%d), repeating: %s",
            len(old),
            sample_size,
            func.__name__,
        )
        old = func(old, unpack_iterable(ss_gen, 2 * sample_size))
        if len(old) >= sample_size:
            return old

    raise ValueError(f"Could not create enough SMILES from model, got {len(old)}")


def sample_test_data(
    clm: VocabMultinomialCLM, sample_size: int, train_set: set[str], n_jobs: int
) -> tuple[list[tuple[str, Chem.Mol]], SampleInfo]:
    """Generates sampled SMILES from the chemical language model.

    Args:
        clm: The chemical language model.
        sample_size: The desired sample size.
        train_set: A set of SMILES strings used for training.
        n_jobs: Number of parallel jobs to use.

    Returns:
        A tuple with a list of `MoleculeData` and a `SampleInfo` object.
    """
    logger.info("Generating SMILES (2x sample size)")

    # Generate 2x `sample size` smiles
    # we dont need randomization as we dont use the scores
    ss_gen = get_processed_smis(clm, None, n_jobs, False)
    proc_smis = unpack_iterable(ss_gen, 2 * sample_size)

    # Check how many of the first `sample_size` smiles are valid
    valids = [x.mol is not None for x in proc_smis]
    validity = sum(valids[:sample_size]) / len(valids[:sample_size])

    # assert no empty string in cans
    def _get_valid(old: list[str], new: list[GenSmi]) -> list[str]:
        return old + [x.smi for x in new if x.mol]

    more_cans = _get_sample_size(_get_valid, ss_gen, sample_size, proc_smis)

    # Check how many of the first `sample_size` smiles are unique
    uniqueness = len(set(more_cans[:sample_size])) / len(more_cans[:sample_size])

    def _get_unique(old: list[str], new: list[GenSmi]) -> list[str]:
        valids = _get_valid([], new)
        return list(dict.fromkeys(old + valids))

    # Remove duplicates from the first `sample_size` smiles
    more_uniques = _get_sample_size(_get_unique, ss_gen, sample_size, more_cans)

    # Take the first `sample_size` unique smiles
    cans = more_uniques[:sample_size]

    # Check how many of the unique smiles are novel
    novelty = len(set(cans) - train_set) / len(cans)

    # Convert the canonical SMILES back to molecules
    mols = mols_from_smis(cans, n_jobs)

    mol_data = list(zip(cans, mols, strict=True))
    sample_info = SampleInfo(validity, uniqueness, novelty)

    return mol_data, sample_info


@skip_if_exists
def build_eval_data(
    save_path: StrPath,
    model: ModelParams,
    model_conf: Model,
    sample_size: int,
    fp_radius: int,
    fp_n_bits: int,
    test_train_set: set[str],
    model_path: StrPath,
    n_jobs: int,
) -> None:
    """Gets the eval data and saves it to the specified path.

    Samples distribution data from the model, calculates the descriptors,
    and compares the descriptors with the comparison.

    Args:
        save_path: Path to save the test data.
        model: The model parameters.
        model_conf: Model configuration.
        max_len: Maximum sequence length.
        sample_size: The number of samples to take.
        fp_radius: The radius of the Morgan fingerprint.
        fp_n_bits: The number of bits in the Morgan fingerprint.
        test_train_set: The set of SMILES strings from the training data.
        model_path: The path to the model.
        n_jobs: The number of jobs to use for processing.
    """
    save_path = Path(save_path)

    # load the CLM from the model path
    clm = load_model(
        model.layers, model_conf.max_len, model.random, model_path, "skip", model_conf=model_conf
    )

    # sample test data from the CLM to get validity, ... and `sample_size` SMILES
    try:
        mol_data, sample_info = sample_test_data(clm, sample_size, test_train_set, n_jobs)
    except ValueError as e:
        logger.warning("Skipped evaluation for %s due to an error: %s", save_path, e)
        save_path.write_bytes(pickle.dumps({"error": str(e)}))
        return

    logger.info("Create comparison data...")
    # calculate descriptors
    name = f"{int(save_path.stem):02d}" if save_path.stem.isnumeric() else save_path.stem
    data = create_distribution_data(name, mol_data, fp_radius, fp_n_bits, n_jobs, sample_info)

    # get the keys for the comparison data
    *_, comp_path = get_distribution_data(model, model.target)
    # score the distribution differences between
    # the test data and the comparison data
    logger.info("Comparing data...")
    curr_comp = DistributionData.load(comp_path)
    data = compare_data(curr_comp, data)

    # save the test data
    data.dump(save_path)


def plot_eval_scores(model: ModelParams) -> None:
    """Plots the evaluation results.

    Args:
        model: Model parameters.
    """
    import pandas as pd
    from matplotlib import pyplot as plt

    tests_path = (model.output / "scores/{epoch:03d}.pkl").parent

    eval_scores_paths = list(tests_path.glob("*.pkl"))

    if not eval_scores_paths:
        logger.warning("No evaluations found")
        return

    max_epoch = max(int(x.stem) for x in eval_scores_paths)

    stored_epochs: list[Epoch] = []

    for epoch in tqdm(range(1, max_epoch + 1)):
        eval_scores_path = model.output / f"scores/{epoch:03d}.pkl"

        data_content = pickle.loads(eval_scores_path.read_bytes())
        try:
            data = DistributionData.loads(data_content)
        except msgspec.ValidationError:
            msgspec.convert(data_content, dict[Literal["error"], str])
            logger.info(
                "Epoch %d was skipped due to an error during evaluation scores calculation", epoch
            )
            continue
        if not data.sub:
            raise ValueError(f"Epoch {epoch} does not have comparison data")

        # load the comparison with chembl or chembl_excl_target
        sub = data.sub

        epoch_data = Epoch(
            epoch,
            data.validity,
            data.uniqueness,
            data.novelty,
            mean(data.qed_scores),
            mean(data.sa_scores),
            data.npains_score,
            kl_div_score(*sub.kl_divs.values(), sub.int_sim),
            exp(-0.2 * sub.fcd_score),
        )

        stored_epochs.append(epoch_data)

    epoch_df = pd.DataFrame([x.dumps() for x in stored_epochs])

    if len(epoch_df) == 0:
        return

    epoch_df = epoch_df.set_index("epoch")

    epoch_df.plot(
        subplots=True, sharex=True, layout=(4, 2), xlim=(1, max_epoch + 1), figsize=(14, 14)
    )

    fig = plt.gcf()
    fig.tight_layout()
    plot_path = Path(tests_path) / "plot.png"
    fig.savefig(plot_path)

    logger.info("Score plot created at: %s", plot_path)
