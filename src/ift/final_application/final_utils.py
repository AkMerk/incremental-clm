"""Functions for the final application of the IFT pipeline, including sampling, filtering, and calculating perplexities."""

# ruff: noqa: E501
from __future__ import annotations

import logging
import math
from collections.abc import Generator
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from tqdm import trange

from ift.external.chem_tools import auto_parallel, mol_from_smi, mol_to_smi
from ift.external.chem_tools.descriptors import calc_mol_weight
from ift.external.chem_tools.fingerprints import MorganGenerator
from ift.external.chem_tools.randomized import augment_smis
from ift.external.simple_io import read_compressed, write_csv_compressed
from ift.utils import get_multiple, set_multiple, skip_if_exists

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl
    from rdkit import Chem

    from ift._types import Float32Array, StrPath
    from ift.backend.smis import StoredSmi
    from ift.external.lstm_clm.clm import VocabMultinomialCLM
    from ift.incremental.configuration import Configuration

logger = logging.getLogger(__name__)
SIMILARITY_THRESHOLD = 0.8
EXACT_WEIGHT_THRESHOLD = 0.0001  # for floatings point errors


@lru_cache
def _get_smiles_set(path: StrPath) -> set[str]:
    """Get a cached set of SMILES from the DataFrame at `path`."""
    with Path(path).open("rb") as f, read_compressed(f) as reader:
        return set(reader.read().decode().splitlines())


def _has_substruct(mol: Chem.Mol, train_mols: Sequence[Chem.Mol]) -> bool:
    """Check if SMILES has the exact molecular weight in the training set."""
    return any(train_mol.HasSubstructMatch(mol) for train_mol in train_mols)


def _has_exact_weight(mol: Chem.Mol, train_weights: Sequence[float]) -> bool:
    """Check if SMILES has the exact molecular weight in the training set."""
    weight = calc_mol_weight(mol)
    return any(
        abs(train_weight - weight) < EXACT_WEIGHT_THRESHOLD for train_weight in train_weights
    )


def _unpack_data(conf: Configuration) -> list[StoredSmi]:
    """Put the all the training data in one box."""
    return [x for box in conf.data.values() for x in box]


def _sample_smis(
    clm: VocabMultinomialCLM | Generator[VocabMultinomialCLM], sample_size: int
) -> list[str]:
    """Sample SMILES from the model."""
    # Generate samples
    if isinstance(clm, Generator):
        clm = next(clm)

    n_batches = math.ceil(sample_size / 1024)
    samples, _ = clm.generate(n_batches, batch_size=1024, verbose=1)
    samples = samples[:sample_size]
    # Decode samples
    return clm.vocab.decode(samples)


@skip_if_exists
def sample_smis(
    save_path: StrPath,
    clm: VocabMultinomialCLM | Generator[VocabMultinomialCLM],
    sample_size: int,
    n_jobs: int,
) -> None:
    """Samples and processes SMILES from the model.

    Creates a CSV file with the sampled (canonical) SMILES and a validity flag.

    Args:
        save_path: Path to save the sampled SMILES.
        clm: Chemical language model to sample from (or a generator).
        sample_size: Number of SMILES to sample.
        n_jobs: Number of parallel jobs to use for processing.
    """
    import polars as pl

    smis = _sample_smis(clm, sample_size)
    # Convert SMILES to RDKit molecules
    mols = auto_parallel(mol_from_smi, smis, n_jobs=n_jobs, verbose=1)

    # Convert valid RDKit molecules back to canonical SMILES
    valid_ix = [ix for ix, mol in enumerate(mols) if mol is not None]
    valid_mols = [mols[ix] for ix in valid_ix]
    cans = auto_parallel(mol_to_smi, valid_mols, n_jobs=n_jobs, verbose=1)

    # just append invalid smiles
    invalid_ix = [ix for ix, mol in enumerate(mols) if mol is None]
    invalid_smis = [smis[ix] for ix in invalid_ix]

    raw_df = pl.DataFrame(
        {
            "ix": valid_ix + invalid_ix,
            "smiles": cans + invalid_smis,
            "is_valid": [True] * len(valid_ix) + [False] * len(invalid_ix),
        }
    )
    # sort the dataframe back to the original order
    raw_df = raw_df.sort("ix").drop("ix")

    raw_df.write_csv(Path(save_path))


def build_variants(
    variants_path: StrPath,
    all_valids: Sequence[str],
    all_invalids: Sequence[str],
    n_jobs: int,
    verbose: int = 0,
) -> None:
    """Build the variants for the perplexity calculation.

    Creates a CSV file with the 10 variants for each valid SMILES plus the invalids.

    Args:
        variants_path: Path to save the generated variants.
        all_valids: List of valid SMILES strings.
        all_invalids: List of invalid SMILES strings.
        n_jobs: Number of parallel jobs to use.
        verbose: Verbosity level.
    """
    import polars as pl

    variants_path = Path(variants_path)
    old_variants = pl.read_csv(variants_path) if variants_path.exists() else None
    old_set: set[str] = set(old_variants["key"]) if old_variants is not None else set()
    all_valids = list(set(all_valids) - old_set)
    all_invalids = list(set(all_invalids) - old_set)

    if not (all_invalids or all_invalids):
        logger.info("No new variants sampled, skipping variant augmentation...")
        return

    valid_variants = augment_smis(all_valids, 10, n_jobs, verbose)
    reshaped_variants = np.array(valid_variants).reshape(-1, 10).tolist()
    invalid_variants = [[x, *9 * [np.nan]] for x in all_invalids]

    cols = [f"variant{ix}" for ix in range(10)]
    variants = pl.DataFrame(reshaped_variants + invalid_variants, schema=cols, orient="row")
    variants = variants.insert_column(0, pl.Series("key", all_valids + all_invalids))

    if old_variants is not None:
        variants = pl.concat([old_variants, variants])

    write_csv_compressed(variants_path, variants)


def perplexities_from_variants(
    variants: pl.DataFrame, clm: VocabMultinomialCLM, verbose: int = 0
) -> tuple[Float32Array, Float32Array]:
    """Calculate the perplexities for the variants with the provided model.

    Args:
        variants: DataFrame containing the variants.
        clm: Chemical language model to use for the perplexity calculation.
        verbose: Verbosity level.

    Returns:
         A tuple containing the mean perplexities and all perplexities.
    """
    import polars as pl

    from ift.external.lstm_clm.clm.perplexity import (
        build_default_prior_probs,
        perplexity_from_samples,
    )

    # invalid variants have only the first variant
    invalid_ix = variants.with_row_index().filter(pl.col("variant1").is_null())["index"]
    for ix in range(1, 10):
        variants = variants.with_columns(pl.col(f"variant{ix}").fill_null(pl.col("variant0")))

    # encode the variants
    inputs = clm.vocab.encode(variants.drop("key").to_numpy().flatten())

    # calculate the perplexity
    prior_probs = build_default_prior_probs(clm.vocab.tokens, clm.vocab.special_tokens)
    perp = perplexity_from_samples(clm, 1024, inputs, None, prior_probs, verbose)
    perp_arr: Float32Array = perp.numpy()

    reshaped_perp = perp_arr.reshape(-1, 10)
    mean_perp = reshaped_perp.mean(axis=1)

    # set the other variants of the invalid variants back to NaN
    reshaped_perp[invalid_ix, 1:] = np.nan

    return mean_perp, reshaped_perp


def calculate_naive_perplexities(
    pretrained_model: StrPath, variants_path: StrPath, clm: VocabMultinomialCLM, verbose: int = 0
) -> dict[str, float | None]:
    """Calculate the base perplexities for the variants.

    Creates a JSON file with the mean perplexity for each canonical SMILES + invalids.

    Args:
        pretrained_model: Path to the pretrained model.
        variants_path: Path to the variants CSV file.
        clm: Chemical language model to use for the perplexity calculation.
        verbose: Verbosity level.
    """
    import polars as pl

    variants = pl.read_csv(Path(variants_path))

    naive_perp: dict[str, float | None] = {}

    chunk_size = 4096
    for start in trange(0, len(variants), chunk_size):
        sub_variants = variants[start : start + chunk_size]

        existing = get_multiple(pretrained_model, set(sub_variants["key"]))
        naive_perp.update(existing)

        sub_variants = sub_variants.filter(~pl.col("key").is_in(existing))

        if sub_variants.is_empty():
            continue

        mean_perp, _ = perplexities_from_variants(sub_variants, clm, verbose)

        new_perp: dict[str, float] = dict(
            zip(sub_variants["key"].to_list(), mean_perp.tolist(), strict=True)
        )
        set_multiple(pretrained_model, new_perp)

        naive_perp.update(new_perp)

    return naive_perp


@skip_if_exists
def calculate_perplexities(
    calculated_samples_path: StrPath,
    raw_samples_path: StrPath,
    naive_perp: dict[str, float | None],
    all_variants: pl.DataFrame,
    clm: VocabMultinomialCLM,
    verbose: int = 0,
) -> None:
    """Calculate the perplexities for the samples.

    Creates a CSV file with the samples, their frequencies,
    their base and model-specific perplexities.

    Args:
        calculated_samples_path: Path to save the calculated perplexities to.
        raw_samples_path: Path to the raw samples CSV file.
        naive_perp: Dictionary with the naive perplexities.
        all_variants: DataFrame with the variants for each SMILES.
        clm: Chemical language model to use for the perplexity calculation.
        verbose: Verbosity level.
    """
    import polars as pl

    naive_perp[""] = 0.0

    calculated_samples_path = Path(calculated_samples_path)

    # add an empty smiles to the variants
    # all_variants.loc["", :] = ["", *(9 * [np.nan])] # noqa: ERA001

    samples_df = pl.read_csv(Path(raw_samples_path))

    freq_dict = samples_df["smiles"].value_counts()

    # only keep one sample of each unique smiles
    # empty smiles (directly sampled end token) are presented as NaN in the csv
    # get the frequency of each smiles for this run
    samples_df = (
        samples_df.with_columns(pl.col("smiles").fill_null(""))
        .unique("smiles")
        .with_columns(
            pl.col("smiles")
            .replace_strict(freq_dict["smiles"], freq_dict["count"])
            .alias("frequency")
        )
    )

    # only map the smiles which are present in the dataframe
    unique_smis = set(samples_df["smiles"])
    bw_keys = unique_smis & set(naive_perp)

    sub_naive_perp = {k: naive_perp[k] for k in bw_keys}

    if len(bw_keys) < len(unique_smis):
        unique_smis - bw_keys
        raise ValueError("Some base weights are missing")
    if "" in sub_naive_perp:
        # so its always below our filter threshold
        sub_naive_perp[""] = 0.0
    if None in sub_naive_perp.values():
        raise ValueError("Some base weights are None")

    samples_df = samples_df.with_columns(
        pl.col("smiles").replace_strict(sub_naive_perp).alias("naive_perplexity")
    )

    smiles2ix = {s: ix for ix, s in enumerate(samples_df["smiles"])}

    variants = (
        all_variants.filter(pl.col("key").is_in(smiles2ix))
        .with_columns(pl.col("key").replace_strict(smiles2ix).alias("order"))
        .sort("order")
        .drop("order")
    )

    mean_perp, reshaped_perp = perplexities_from_variants(variants, clm, verbose)

    samples_df = samples_df.with_columns(pl.Series("perplexity", mean_perp))

    # initialize columns for each variant and its perplexity with the respective dtype
    # fill the columns with the variants and their perplexities
    for ix in range(10):
        samples_df = samples_df.with_columns(
            variants[f"variant{ix}"], pl.Series(f"perplexity{ix}", reshaped_perp[:, ix])
        )

    # adjust the perplexity of the empty smiles
    samples_df = samples_df.with_columns(
        pl.when(pl.col("smiles") == "")
        .then(np.inf)
        .otherwise(pl.col("perplexity"))
        .alias("perplexity"),
        pl.when(pl.col("smiles") == "")
        .then(np.inf)
        .otherwise(pl.col("naive_perplexity"))
        .alias("naive_perplexity"),
    )

    samples_df.write_csv(calculated_samples_path)


def filter_df(
    df: pl.DataFrame,
    train_set: set[str],
    top_all: set[str],
    artifacts: set[str],
    chembl_path: StrPath,
    surechembl_path: StrPath,
    n_jobs: int,
) -> pl.DataFrame:
    """Filter the samples based on various criteria.

    Args:
        df: DataFrame containing the samples to filter.
        train_set: Set of SMILES used for training.
        top_all: Set of SMILES that were in the "all"-strategy model.
        artifacts: Set of SMILES with too low naive perplexity.
        chembl_path: Path to ChEMBL SMILES file.
        surechembl_path: Path to SureChEMBL SMILES file.
        n_jobs: Number of parallel jobs to use for processing.

    Returns:
        Filtered polars DataFrame.
    """
    import polars as pl

    chembl_path = Path(chembl_path)
    surechembl_path = Path(surechembl_path)

    train_mols = [mol_from_smi(smi, assert_valid=True) for smi in train_set]
    train_weights = [calc_mol_weight(mol) for mol in train_mols]
    train_fps = MorganGenerator(3, 2048).get_many(train_mols)

    def rdkit_filters(smi: str) -> str:
        """Filter the SMILES based on various RDKit criteria."""
        msg = ""

        mol = mol_from_smi(smi, assert_valid=True)

        # Substructure filter
        if _has_substruct(mol, train_mols):
            msg += ":has_substruct"

        # Exact weight filter
        if _has_exact_weight(mol, train_weights):
            msg += ":has_exact_weight"

        # Similarity filter
        fp_gen = MorganGenerator(3, 2048)
        fp = fp_gen.get(mol)
        max_sim = max(fp_gen.bulk_similarity(fp, train_fps))

        if max_sim > SIMILARITY_THRESHOLD:
            msg += ":too_similar"

        return msg

    is_valid = df["is_valid"]

    canonicals = df.filter(pl.col("is_valid"))["smiles"]
    canonicals_set = set(canonicals)

    # Filter out too basey molecules
    artifacts_set = artifacts & canonicals_set
    artifacts_mask = canonicals.is_in(artifacts_set)

    # Filter out molecules in training set
    in_training = canonicals.is_in(train_set)

    # Filter out molecules in all
    in_all = canonicals.is_in(top_all)

    # Check which molecules are in ChEMBL and SureChEMBL

    # build a set for perfomant comparison with the large datasets (chembl, surechembl)
    chembl = _get_smiles_set(chembl_path)
    chembl_maps = canonicals_set & chembl
    in_chembl = canonicals.is_in(chembl_maps)

    surechembl = _get_smiles_set(surechembl_path)
    surechembl_maps = canonicals_set & surechembl
    in_surechembl = canonicals.is_in(surechembl_maps)

    # Additional filters defined in function:
    # return a string with the filters that apply
    canonicals_ls: list[str] = list(canonicals_set)
    additional_states = auto_parallel(rdkit_filters, canonicals_ls, n_jobs=n_jobs, verbose=1)
    additional_states_dict = dict(zip(canonicals_ls, additional_states, strict=True))
    expanded_additional_states = canonicals.replace_strict(additional_states_dict)

    df = df.with_columns(
        pl.when(is_valid).then(pl.lit("")).otherwise(pl.lit(":invalid")).alias("states")
    )
    valid_df = df.filter(is_valid)
    states = {
        "artifacts": artifacts_mask,
        "in_training": in_training,
        "in_chembl": in_chembl,
        "in_surechembl": in_surechembl,
        "in_all": in_all,
    }
    for state, mask in states.items():
        valid_df = valid_df.with_columns(
            pl.when(mask)
            .then(pl.col("states") + f":{state}")
            .otherwise(pl.col("states"))
            .alias("states")
        )

    return pl.concat(
        [df.filter(~is_valid), valid_df.with_columns(pl.col("states") + expanded_additional_states)]
    ).sort("perplexity")


@skip_if_exists
def actual_filter(
    save_path: StrPath,
    dfs: Sequence[pl.DataFrame],
    train_set: set[str],
    naive_perp_threshold: float,
    chembl_path: StrPath,
    surechembl_path: StrPath,
    n_jobs: int,
    top_all: set[str] | None = None,
) -> None:
    """Filter the samples based on various criteria and save the result.

    Creates a CSV file with the filtered samples, their summed frequencies,
    the minimum base perplexity and the minimum model-specific perplexity
    and the filter steps that applied.

    Args:
        save_path: Path to save the filtered samples.
        dfs: List of DataFrames to filter.
        train_set: Set of SMILES used for training.
        naive_perp_threshold: Threshold for the naive perplexity filter.
        chembl_path: Path to the ChEMBL SMILES file.
        surechembl_path: Path to the SureChEMBL SMILES file.
        n_jobs: Number of parallel jobs to use.
        top_all: Set of SMILES strings that were present in the "all"-strategy model.
            Defaults to None.
    """
    import polars as pl

    if top_all is None:
        top_all = set()

    excerpt_dfs = [
        df.select("smiles", "is_valid", "frequency", "naive_perplexity", "perplexity") for df in dfs
    ]

    merged_df = pl.concat(excerpt_dfs)
    freq_sums = merged_df.group_by("smiles").agg(pl.col("frequency").sum())
    # but should be the same for all dfs
    naive_perp_mins = merged_df.group_by("smiles").agg(pl.col("naive_perplexity").min())
    perp_mins = merged_df.group_by("smiles").agg(pl.col("perplexity").min())

    merged_df = merged_df.unique("smiles").with_columns(
        pl.col("smiles")
        .replace_strict(freq_sums["smiles"], freq_sums["frequency"])
        .alias("frequency"),
        pl.col("smiles")
        .replace_strict(naive_perp_mins["smiles"], naive_perp_mins["naive_perplexity"])
        .alias("naive_perplexity"),
        pl.col("smiles")
        .replace_strict(perp_mins["smiles"], perp_mins["perplexity"])
        .alias("perplexity"),
    )

    artifacts: set[str] = set(
        merged_df.filter(pl.col("naive_perplexity") < naive_perp_threshold)["smiles"]
    )

    merged_df = filter_df(
        merged_df, train_set, top_all, artifacts, chembl_path, surechembl_path, n_jobs
    )

    merged_df = merged_df.sort("perplexity")

    merged_df.write_csv(Path(save_path))


__all__ = [
    "actual_filter",
    "build_variants",
    "calculate_naive_perplexities",
    "calculate_perplexities",
    "filter_df",
    "perplexities_from_variants",
    "sample_smis",
]
