"""Configuration class for incremental training."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import Self, override

from ift.backend.smis import StoredSmi
from ift.constants import ALL, HOLDOUT
from ift.dstruct import Struct
from ift.external.simple_io import write_structured
from ift.incremental.data import TrainData, build_data
from ift.setup import RunSettings, Settings, SplittingMethod

if TYPE_CHECKING:
    import polars as pl

    from ift._types import StrPath, TrainName


logger = logging.getLogger(__package__)


class Configuration(Struct):
    """Defines the store/load interface for logs."""

    EXCLUDE: ClassVar[set[str]] = {"run_dir"}
    """List of attributes not to dump."""
    run: RunSettings
    """Run settings"""
    data: TrainData
    """Training Data"""
    run_dir: Path
    """Run directory"""

    @override
    @classmethod
    def build(cls, path: StrPath) -> Self:
        """Loads the configuration from a run directory.

        Args:
            path: Path to the run directory.

        Returns:
            The loaded configuration.
        """
        run_dir = Path(path)
        data: dict[str, Any] = cls.read(run_dir / "config.json")
        data["run_dir"] = run_dir
        obj = cls.builds(data)
        workspace = obj.run_dir.parent.parent
        obj.run._settings = Settings.load(workspace / "settings.toml")  # noqa: SLF001
        return obj

    @override
    @classmethod
    def builds(cls, data: dict[str, Any]) -> Self:
        """Build configuration from dictionary.

        Args:
            data: A dictionary to load the config from.

        Returns:
           The loaded configuration object.
        """
        new_data: dict[TrainName, list[StoredSmi]] = {}

        if "run" not in data:  # REMOVE: BACKWARDS COMPATIBILITY

            def _parse_smi(smi_str: str) -> StoredSmi:
                """Parses a SMILES with its score."""
                smi, score_str = smi_str.split(";", 1)
                return StoredSmi(smi=smi, score=float(score_str))

            def _parse_smis(smis_str: str, process: bool = True) -> list[StoredSmi]:
                """Parses a string of SMILES and scores into a StoredSmi list."""
                if smis_str == "":
                    return []
                parsed = [_parse_smi(smi_str) for smi_str in smis_str.split(", ")]
                if process:
                    parsed = [x.process() for x in parsed]
                return parsed

            data["run"] = data.pop("data")
            for tn, tn_data in data["run"].pop("data").items():
                if isinstance(tn_data, str):
                    new_data[tn] = _parse_smis(tn_data)
                else:
                    new_data[tn] = _parse_smis(", ".join((tn_data["train"], tn_data["test"])))

            if isinstance(data["run"]["series"], list):
                data["run"]["series"] = ", ".join(data["run"]["series"])

            data["data"] = new_data

            split = data["run"]["split"]
            data["run"]["split"] = "focused" if split == "diff_values" else split

            conf = cls.loads(data)
            conf.save()
        else:
            for tn, tn_data in data["data"].items():
                new_data[tn] = [StoredSmi(smi, score) for smi, score in tn_data]

        data["data"] = new_data

        return cls.loads(data)

    @override
    def saves(self) -> dict[str, Any]:
        """Prepares the config for dumping."""
        new_data: dict[TrainName, list[tuple[str, float]]] = {}

        for tn, tn_data in self.data.items():
            new_data[tn] = [(x.smi, x.score) for x in tn_data]

        data = self.dumps()
        data["data"] = new_data
        return data

    @override
    def save(self) -> None:  # type: ignore[override]
        """Dumps the configuration to the run directory."""
        data = self.saves()
        write_structured(self.run_dir / "config.json", data, indent=2)

    @property
    def evaluated_path(self) -> Path:
        """Returns the path to the evaluation data file."""
        return self.run_dir / "runs" / "evaluated.json"

    @property
    def train_names(self) -> list[TrainName]:
        """Returns a list of training names."""
        return list(self.data.keys())

    @property
    def final_name(self) -> tuple[TrainName, bool]:
        """Returns the final train name and whether it is evaluable.

        Returns:
            A tuple with the final train name and a bool if its available.
        """
        split = self.run.split
        train_names = self.train_names

        if split == SplittingMethod.HOLDOUT:
            if train_names != [HOLDOUT]:
                raise ValueError("Holdout set is missing.")

            return HOLDOUT, False

        if split == SplittingMethod.ALL:
            if train_names != [ALL]:
                raise ValueError("All set is missing.")

            return ALL, False

        if not train_names[-1] == HOLDOUT:
            raise ValueError("Holdout set is missing.")
        if len(train_names) < 2:  # noqa: PLR2004
            raise ValueError("None or only one train set is present.")

        return train_names[-2], True


def create_conf(  # noqa: PLR0913
    run_dir: StrPath,
    df: pl.DataFrame,
    identifier: str,
    split: SplittingMethod,
    n_boxes: int,
    holdout_frac: float,
    augmentation: int,
    layers: int,
    last_only: bool = False,
    sample_size: int = 2048,
    rep: int = -1,
) -> Configuration:
    """Creates a configuration file for a new incremental training run.

    Args:
        run_dir: Directory to save the configuration file. Must not exist.
        df: DataFrame with identifier, smiles and value columns.
        identifier: Series identifier.
            If it does not exist, the first identifier that starts
            with the given string is used.
            If multiple or none identifiers are found, an error is raised.
        split: Splitting method.
            Either 'values', 'focused', 'random', 'scaffolds', 'holdout', or 'all'.
        n_boxes: Number of boxes.
        holdout_frac: Keep ratio for holdout set. Use 0.0 for final configuration.
        augmentation: Augmentation level. -1 for random.
        layers: Number of layers.
        last_only: If false only trains with final step.
        sample_size: Sample size for training.
        rep: Repetition index. For random splits.

    Returns:
        The created Configuration object.

    Raises:
        ValueError: If the run directory already exists or if no or multiple identifiers
            are found.
    """
    import polars as pl

    run_dir = Path(run_dir)
    if run_dir.exists():
        raise ValueError(f"{run_dir} already exists")

    group = df.filter(pl.col("identifier") == identifier)
    if group.is_empty():
        prev_identifier = identifier
        logger.warning("Warning: Identifier %s not found in the DataFrame", identifier)
        group = df.filter(pl.col("identifier").str.starts_with(identifier))
        if group.is_empty():
            raise ValueError(f"Identifier {identifier} not found in the DataFrame")
        identifiers = group["identifier"].to_numpy()
        if not all(i == identifiers[0] for i in identifiers):
            raise ValueError(f"Multiple identifiers found: {identifiers}")
        identifier = identifiers[0]
        logger.info("Using %s instead of %s as identifier", identifier, prev_identifier)

    smis = [StoredSmi(x["smiles"], x["value"]) for x in group.iter_rows(named=True)]
    data = build_data(smis, split, n_boxes, holdout_frac, rep)

    conf = Configuration(
        run=RunSettings(
            series=identifier,
            split=split,
            n_boxes=n_boxes,
            train_size=0.9,
            holdout_frac=holdout_frac,
            rep=rep,
            sample_size=sample_size,
            augmentation=augmentation,
            last_only=last_only,
            layers=layers,
        ),
        data=data,
        run_dir=run_dir,
    )
    # validate
    return conf.convert(conf)


__all__ = ["Configuration", "create_conf"]
