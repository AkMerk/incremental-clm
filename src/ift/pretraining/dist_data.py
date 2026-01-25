"""Functions for generating and comparing data for model evaluation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ift.constants import CHEMBL
from ift.external.chem_tools import auto_parallel
from ift.external.chem_tools.descriptors import (
    calc_internal_similarity_matrix,
    calc_qed,
    calc_sa_scores,
)
from ift.external.chem_tools.external import calc_fcd_stats
from ift.external.chem_tools.filters import filter_pains
from ift.external.chem_tools.fingerprints import MorganGenerator
from ift.external.simple_io import read_lines
from ift.pretraining.descs_stats import (
    CONTINUOUS_DESCRIPTORS,
    DISCRETE_DESCRIPTORS,
    continuous_kldiv,
    discrete_kldiv,
    get_descriptors,
)
from ift.pretraining.dist_structs import DistributionData, ExclKey, SampleInfo, SubDistribution
from ift.utils import mols_from_smis, mols_to_cans, skip_if_exists

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rdkit import Chem

    from ift._types import Float32Array, StrPath
    from ift.pretraining.dist_structs import ExclKey
    from ift.pretraining.model_params import ModelParams

logger = logging.getLogger(__package__)


def get_distribution_data(model: ModelParams, target: str) -> tuple[str | ExclKey, Path, Path]:
    """Build the distribution dataset with keys and paths.

    Args:
        model: The ModelParams object.
        target: The target to use for the distribution. If None, uses ChEMBL.

    Returns:
        A tuple containing the distribution key, data path, and save path.
    """
    data_path = model.test
    comp_path = model.workspace / f"data/comparison/{target}.pkl"

    key = ("excl", target) if target != CHEMBL else CHEMBL
    return key, data_path, comp_path  # type: ignore[return-value]


def get_distribution_sample(filtered_path: StrPath, sample_size: int) -> list[str]:
    """Get a random sample of SMILES from the file.

    Args:
        filtered_path: The path to the file containing SMILES.
        sample_size: The size of the sample to take.

    Returns:
        A list of sampled SMILES.
    """
    # read the smiles from the file
    smis = read_lines(filtered_path)

    # warn on too less data
    if len(smis) < sample_size:
        raise ValueError(f"Not enough data, required {sample_size}, got {len(smis)}")

    # select the sample
    # prevents choice error
    sample_size = min(len(smis), sample_size)
    choices: list[int] = np.random.choice(len(smis), size=sample_size, replace=False).tolist()
    return [smis[ix] for ix in choices]


def build_molecule_data(smis: Sequence[str], n_jobs: int) -> list[tuple[str, Chem.Mol]]:
    """Build molecule data from valid SMILES.

    Args:
        smis: List of SMILES strings.
        n_jobs: Number of parallel jobs to use.

    Returns:
        List of tuples of canonical SMILES and Mol objects.
    """
    # convert the smiles to molecules and then to canonical smiles
    mols = mols_from_smis(smis, n_jobs)
    cans = mols_to_cans(mols, n_jobs, assert_unique=False)
    if dups := len(cans) - len(set(cans)):
        logger.warning("Duplicates in validation data: %s", dups)
    return list(zip(cans, mols, strict=True))


def create_distribution_data(
    key: str | ExclKey,
    mol_data: Sequence[tuple[str, Chem.Mol]],
    radius: int,
    n_bits: int,
    n_jobs: int,
    sample_info: SampleInfo | None = None,
) -> DistributionData:
    """Get distribution data for a dataset.

    Args:
        key: Key of the dataset
        mol_data: List of MoleculeData
        radius: Morgan fingerprint radius
        n_bits: Number of bits
        n_jobs: Number of jobs to run in parallel
        sample_info: SampleInfo. Defaults to None.

    Returns:
        The comparison data
    """
    if sample_info is None:
        sample_info = SampleInfo(1.0, 1.0, 1.0)

    mols = [mol for _, mol in mol_data]
    cans = [can for can, _ in mol_data]

    logger.info("Calculating fingerprints...")
    fps = list(MorganGenerator(radius=radius, n_bits=n_bits).get_many(mols))

    logger.info("Calculating QED scores...")
    qed_scores = auto_parallel(calc_qed, mols, n_jobs, desc="Calculating QED")

    logger.info("Calculating SA scores...")
    sa_scores = calc_sa_scores(mols, n_jobs=16)

    logger.info("Filtering PAINS...")
    npains = filter_pains(mols, n_jobs)
    npains_score = len(npains) / len(mols)

    logger.info("Calculating further descriptors...")
    cont_desc, disc_desc = get_descriptors(mols, n_jobs)

    logger.info("Calculating internal similarity...")
    matrix = calc_internal_similarity_matrix(fps)
    sim_max: Float32Array = np.max(matrix, axis=1)

    logger.info("Calculating Frechet ChemNet Distance...")
    mu, sigma = calc_fcd_stats(cans)

    return DistributionData(
        key,
        cans,
        mols,
        *sample_info,
        fps,
        cont_desc,
        disc_desc,
        sim_max,
        mu,
        sigma,
        qed_scores,
        sa_scores,
        npains,
        npains_score,
    )


@skip_if_exists
def build_distribution_data(
    save_path: StrPath,
    sample_size: int,
    fp_radius: int,
    fp_n_bits: int,
    filtered_path: StrPath,
    key: str | ExclKey,
    n_jobs: int,
) -> None:
    """Creates distribution data for a given dataset.

    This function samples SMILES, calculates fingerprints, descriptors, and FCD
    statistics, and stores the distribution data to a file.

    Args:
        save_path: Path to save the generated data.
        sample_size: Number of samples to use.
        fp_radius: Radius for Morgan fingerprint.
        fp_n_bits: Number of bits for Morgan fingerprint.
        filtered_path: Path to the file containing SMILES.
        key: Key of the data.
        n_jobs: Number of parallel jobs.
    """
    save_path = Path(save_path)

    # Get a `sample size` number of SMILES from the filtered data
    smis = get_distribution_sample(filtered_path, sample_size)

    # get the molecules and the canonical SMILES
    mol_data = build_molecule_data(smis, n_jobs)

    # Create all descriptors etc. for the distribution data
    data = create_distribution_data(key, mol_data, fp_radius, fp_n_bits, n_jobs)

    # Save it to file
    data.dump(save_path)


def compare_distribution_data(
    baseline: DistributionData, test: DistributionData
) -> tuple[dict[str, float], float, float]:
    """Compares the scores between two ComparisonData instances.

    Args:
        baseline: The base comparison data.
        test: The test comparison data.

    Returns:
        A tuple containing a dictionary of KL divergences, the internal similarity,
        and the Frechet ChemNet Distance (FCD).
    """
    import fcd

    kldivs: dict[str, float] = {}

    # now we calculate the kl divergence for the float valued descriptors ...
    for ix, desc in enumerate(CONTINUOUS_DESCRIPTORS):
        kldiv = continuous_kldiv(baseline=baseline.cont_desc[:, ix], sampled=test.cont_desc[:, ix])
        kldivs[desc] = kldiv

    # ... and for the int valued ones.
    for ix, desc in enumerate(DISCRETE_DESCRIPTORS):
        kldiv = discrete_kldiv(baseline=baseline.disc_desc[:, ix], sampled=test.disc_desc[:, ix])
        kldivs[desc] = kldiv

    # pairwise similarity
    kldiv_int_int = continuous_kldiv(baseline=baseline.sim_max, sampled=test.sim_max)

    # Each KL divergence value is transformed to be in [0, 1].
    # Then their average delivers the final score.

    fcd_score = float(
        fcd.calculate_frechet_distance(
            mu1=test.mu, sigma1=test.sigma, mu2=baseline.mu, sigma2=baseline.sigma
        )
    )

    return kldivs, kldiv_int_int, fcd_score


def compare_data(baseline_data: DistributionData, test_data: DistributionData) -> DistributionData:
    """Compares the data and stores the results in the test data.

    Args:
        baseline_data: The baseline DistributionData object.
        test_data: The test DistributionData object.

    Returns:
        The test DistributionData object, with comparison data added.

    Raises:
        ValueError: If the sizes of the data are not equal
    """
    # test data should have the same size as the all data
    if baseline_data.size != test_data.size:  # pragma: no cover
        raise ValueError(
            f"Baseline data has a different size than test data: {baseline_data.size} != {test_data.size}"  # noqa: E501
        )

    # calculate the comparison scores
    kl_divs, int_sim, fcd_score = compare_distribution_data(baseline_data, test_data)

    # store it in the test data object

    test_data.sub = SubDistribution(
        baseline_data.key, kl_divs, int_sim, fcd_score, baseline_data.size
    )
    return test_data
