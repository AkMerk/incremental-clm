"""Process ChEMBL and BindingDB data."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from rdkit import Chem

from ift.constants import DEFAULT_N_JOBS
from ift.external.chem_tools import auto_parallel, mol_to_smi
from ift.utils import skip_if_exists

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl

    from ift._types import StrPath

logger = logging.getLogger(__package__)


# uses 'smiles_string', 'cd_smiles', 'inchi'
def bdb_select_valid_data(bdb_df: pl.DataFrame) -> pl.DataFrame:
    """Selects rows with valid molecular structure data from a BindingDB DataFrame.

    This function filters a BindingDB DataFrame to keep rows where the SMILES string,
    CD SMILES string, or INCHI string provides valid molecular structure information.
    It also creates a unified 'smiles' column.

    Args:
        bdb_df: The input BindingDB polars DataFrame.

    Returns:
         A polars DataFrame with valid molecular structure and smiles column.
    """
    import polars as pl

    def _smi_from_inchi(inchi: str | None) -> str | None:
        """Converts an InChI string to a SMILES string using RDKit."""
        if inchi is None:
            return None

        mol = Chem.MolFromInchi(inchi)  # type: ignore[no-untyped-call]
        return mol_to_smi(mol)

    unique_inchi: list[str | None] = bdb_df["inchi"].unique().to_list()
    jobs_args = [(inchi,) for inchi in unique_inchi]
    cleaned_inchi = dict(
        zip(
            unique_inchi,
            auto_parallel(_smi_from_inchi, jobs_args, n_jobs=DEFAULT_N_JOBS),
            strict=True,
        )
    )

    return (
        bdb_df.rename({"smiles_string": "smiles"})
        .with_columns(
            pl.when(pl.col("smiles").is_null() | (pl.col("smiles") == "to-be-added"))
            .then(pl.col("inchi").replace_strict(cleaned_inchi))
            .otherwise(pl.col("smiles"))
        )
        .filter(pl.col("smiles").is_not_null())
        .drop("inchi")
    )
    # # fill up with chemdraw smiles
    # bdb_df["smiles"] = _fill_up(bdb_df["smiles"], bdb_df["cd_smiles"]) # noqa: ERA001
    # # chem draw smiles contain smi part | xxx -> remove the xxx
    # bdb_df["smiles"] = bdb_df["smiles"].str.split("|").str[0] # noqa: ERA001
    # fill up with inchi


# uses 'affinity_value', 'affinity_type', 'affinity_value_display',
# 'kd', 'ki', 'ic50', 'ec50'
def bdb_filter_values_types_units_relations(bdb_df: pl.DataFrame) -> pl.DataFrame:
    """Filters BindingDB data based on activity values, types, and units.

    This function filters a BindingDB DataFrame based on affinity values, types
    (kd, ki, ic50, ec50), and units. It keeps rows where the affinity values
    are positive, the affinity type matches the allowed types, and no
    inequality is present

    Args:
        bdb_df: Input BindingDB DataFrame.

    Returns:
        A polars DataFrame filtered for valid activity values, types and units.
    """
    import polars as pl

    value_cols = ["kd", "ki", "ic50", "ec50"]
    # select entries where only one value is present
    # remove inequalities
    return (
        bdb_df.filter(
            pl.col("kd").is_not_null()
            | pl.col("ki").is_not_null()
            | pl.col("ic50").is_not_null()
            | pl.col("ec50").is_not_null()
        )
        .with_columns(pl.col("affinity_value").cast(pl.Float32).round(1))
        .with_columns(pl.col("affinity_value_display").str.slice(0, 1).str.replace(" ", "="))
        .filter(pl.col("affinity_value_display") == "=")
        .rename({"affinity_value": "value", "affinity_type": "type"})
        .drop("affinity_value_display", *value_cols)
        .with_columns(pl.lit("nM").alias("unit"))
        .filter(pl.col("value") > 0)
    )


# uses 'pmid', 'doi'
def bdb_get_identifier(bdb_df: pl.DataFrame) -> pl.DataFrame:
    """Merges identifier columns into a single 'identifier' column.

    This function takes a BindingDB DataFrame and merges its PMID, DOI, and
    patent columns into a single 'identifier' column.

    Args:
        bdb_df: Input BindingDB DataFrame.

    Returns:
        A polars DataFrame with identifier column and redundant columns removed.
    """
    import polars as pl

    class PmidSplit(NamedTuple):
        """Convenience class for splitting PMID and patents."""

        pmid: int | None
        patent: str | None

    def split_pmid(
        data: Sequence[str | int | float | None],
    ) -> tuple[tuple[int | None, ...], tuple[str | None, ...]]:
        """Splits the PMID column into PMIDs and patents.

        Args:
            data: Input Series.

        Returns:
            A tuple containing PMIDs and Patents.
        """
        output: list[PmidSplit] = []
        for x in data:
            if x is None:
                output.append(PmidSplit(None, None))
            elif isinstance(x, int):
                output.append(PmidSplit(pmid=x, patent=None))
            elif isinstance(x, float):
                if not x.is_integer():
                    raise ValueError(f"Invalid PMID format: {x}")
                output.append(PmidSplit(pmid=int(x), patent=None))
            # else it is a string
            elif x.startswith("US"):
                output.append(PmidSplit(pmid=None, patent=x))
            elif x.isnumeric() or x.startswith("aid"):
                cleaned_x = x.removeprefix("aid")
                output.append(PmidSplit(pmid=int(cleaned_x), patent=None))
            else:
                raise ValueError(f"Unknown PMID format: {x}")

        return zip(*output, strict=True)  # type: ignore[return-value]

    raw_pmids: list[str | int | float | None] = bdb_df["pmid"].to_list()
    pmids, patents = split_pmid(raw_pmids)
    bdb_df = bdb_df.with_columns(pmid=pl.Series(pmids), patents=pl.Series(patents))
    bdb_df = bdb_df.with_columns(
        ("PMID: " + pl.col("pmid").cast(pl.String))
        .fill_null("DOI: " + pl.col("doi"))
        .fill_null("PATENT: " + pl.col("patents"))
        .alias("identifier")
    )

    return bdb_df.drop("pmid", "doi", "patents")


# uses 'smiles', 'potential_duplicate', 'data_validity_comment'
def chembl_select_valid_data(chembl_df: pl.DataFrame) -> pl.DataFrame:
    """Selects valid and non-missing data from a ChEMBL DataFrame.

    This function filters a ChEMBL DataFrame based on the availability of SMILES
    strings and the absence of duplicate or invalid data flags.

    Args:
        chembl_df: Input ChEMBL DataFrame.

    Returns:
        A polars DataFrame filtered for valid entries and containing 'smiles' column.
    """
    import polars as pl

    return chembl_df.filter(
        pl.col("smiles").is_not_null()
        & (pl.col("potential_duplicate") == 0)
        & pl.col("data_validity_comment").is_null()
    ).drop("potential_duplicate", "data_validity_comment")


# uses 'standard_type', 'standard_units', 'standard_relation'
def chembl_filter_values_types_units_relations(chembl_df: pl.DataFrame) -> pl.DataFrame:
    """Filters ChEMBL data based on activity values, types, and units.

    This function filters a ChEMBL DataFrame based on several criteria related
    to activity data. It keeps rows where the activity value is positive and non-NaN,
    the activity type matches allowed types, and the unit is nM or µM.
    Also converts to non-log values.

    Args:
        chembl_df: Input ChEMBL DataFrame.

    Returns:
        A polars DataFrame filtered for valid activity values, types and units.
    """
    import polars as pl

    def rescale_units(chembl_df: pl.DataFrame) -> pl.DataFrame:
        """Rescales the units of the ChEMBL DataFrame.

        All units are converted to nM and all types to non-logarithmic.

        Args:
            chembl_df: Input ChEMBL DataFrame.

        Returns:
            A polars DataFrame with rescaled values and units.
        """
        # chembl_df["value"] = chembl_df["value"].fillna(-1.0)  # no NaN errors # noqa: ERA001

        # µM to nM
        # recalculate "Log Ki" and "pKi" as "Ki"
        # remove invalid negative values
        chembl_df = (
            chembl_df.with_columns(
                pl.when(pl.col("unit") == "uM")
                .then(pl.col("value") * 1000)
                .otherwise(pl.col("value"))
                .alias("value")
            )
            .with_columns(
                pl.when(pl.col("type").is_in(("Log Ki", "pKi")))
                .then(10 ** -pl.col("value") / 1e-9)
                .otherwise(pl.col("value")),
                pl.when(pl.col("type").is_in(("Log Ki", "pKi")))
                .then(pl.lit("Ki"))
                .otherwise(pl.col("type"))
                .alias("type"),
            )
            .with_columns(pl.col("value").round(1), pl.lit("nM").alias("unit"))
            .filter(pl.col("value") > 0)
        )

        ### CHECK IF THERE ARE LOG VALUES REMAINING
        lower_types = chembl_df["type"].str.to_lowercase()
        lower_types = lower_types.filter(lower_types != "potency")  # as it starts with "p"

        if lower_types.str.contains("log").any() or lower_types.str.starts_with("p").any():
            found_types = lower_types[
                lower_types.str.contains("log") | lower_types.str.starts_with("p")
            ]
            raise ValueError(f"Unexpected log values in 'type' column. {found_types}")
        ###

        return chembl_df

    # Filter for activity types
    activity_types = ["Ka", "XC50", "Log Ki", "Kd", "Ki", "EC50", "IC50", "Activity", "Potency"]
    # Filter for units
    units = ["nM", "uM"]
    # Filter out inequalities
    chembl_df = (
        chembl_df.filter(
            pl.col("standard_type").is_in(activity_types)
            & pl.col("standard_units").is_in(units)
            & (pl.col("standard_relation").is_null() | (pl.col("standard_relation") == "="))
        )
        .drop("standard_relation")
        .rename({"standard_type": "type", "standard_units": "unit", "standard_value": "value"})
    )

    return rescale_units(chembl_df)


# uses 'pubmed_id', 'doi', 'patent_id', 'chembl_aid'
def chembl_get_identifier(chembl_df: pl.DataFrame) -> pl.DataFrame:
    """Merges identifier columns into a single 'identifier' column.

    This function takes a ChEMBL DataFrame and merges its PMID, DOI, patent, and
    chembl_aid columns into a single 'identifier' column.

    Args:
        chembl_df: Input ChEMBL DataFrame.

    Returns:
        A polars DataFrame with identifier column and redundant columns removed.
    """
    import polars as pl

    return chembl_df.with_columns(
        ("PMID: " + pl.col("pubmed_id").cast(pl.String))
        .fill_null("DOI: " + chembl_df["doi"])
        .fill_null(
            "PATENT: "
            + chembl_df["patent_id"].cast(pl.String).str.replace("-B2", "").str.replace("-", "")
        )
        .fill_null("CAID: " + pl.col("chembl_aid").cast(pl.String))
        .alias("identifier")
        # Raises error if empty
    ).drop("pubmed_id", "doi", "patent_id", "chembl_aid")


def chembl_set_species(chembl_df: pl.DataFrame) -> pl.DataFrame:
    """Maps the species ID to a human-readable name and filter to 'Homo sapiens'.

    This function maps species IDs in a ChEMBL DataFrame to human-readable names.
    Only rows where the species is 'Homo sapiens' or unknown are kept.

    Args:
        chembl_df: Input ChEMBL DataFrame.

    Returns:
        A polars DataFrame with species mapped to names, and filtered for human.
    """
    import polars as pl

    species_map = {
        9606.0: "Homo sapiens",
        9615.0: "Canis familiaris",
        54806.0: "Suarus chinesis",
        10036.0: "Mesocricetus auratus",
        9527.0: "Cercopithecidae",
    }

    def _get_species(x: float | None) -> str | None:
        """Return NaN if x is NaN, else maps the id to a string.

        Args:
            x: Input species id or nan

        Returns:
            The resulting name or NaN.

        Raises:
            KeyError: If the species id is unknown
        """
        if x is None:
            return None
        species = species_map.get(x)
        if not species:
            raise KeyError(f"species id not known: {x}")
        return species

    mapped_species = {spec_id: _get_species(spec_id) for spec_id in chembl_df["species"].unique()}

    return chembl_df.with_columns(pl.col("species").replace_strict(mapped_species)).filter(
        (pl.col("species") == "Homo sapiens") | pl.col("species").is_null()
    )


@skip_if_exists
def process_chembl_data(output_path: StrPath, input_path: StrPath) -> None:
    """Processes ChEMBL data, applying various filtering and transformation steps.

    Args:
        output_path: Path to save the processed ChEMBL data.
        input_path: Path to the raw ChEMBL data file.
    """
    import polars as pl

    chembl_df = pl.read_csv(Path(input_path))

    if chembl_df.is_empty():
        Path(input_path).unlink()
        raise ValueError("chembl_df is empty, removing...")

    logger.info("Targets for ChEMBL: %s", chembl_df["target"].unique().to_list())

    chembl_df = chembl_select_valid_data(chembl_df)
    chembl_df = chembl_filter_values_types_units_relations(chembl_df)
    chembl_df = chembl_get_identifier(chembl_df)

    chembl_df = chembl_set_species(chembl_df)

    chembl_df.write_csv(Path(output_path))


@skip_if_exists
def process_bindingdb_data(output_path: StrPath, input_path: StrPath) -> None:
    """Processes BindingDB data applying various filtering and transformation steps.

    Args:
        output_path: Path to save the processed BindingDB data.
        input_path: Path to the raw BindingDB data file.
    """
    import polars as pl

    output_path = Path(output_path)

    bdb_df = pl.read_csv(Path(input_path), infer_schema=False)

    bdb_df = bdb_select_valid_data(bdb_df)

    # target is already named target

    bdb_df = bdb_filter_values_types_units_relations(bdb_df)

    # do not rescale units as they are already in nM

    bdb_df = bdb_get_identifier(bdb_df)

    bdb_df.write_csv(output_path)
