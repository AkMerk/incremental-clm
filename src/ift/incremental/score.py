"""Functions to collect and process results for final evaluation."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from ift.constants import DEFAULT_N_JOBS
from ift.external.chem_tools import auto_parallel
from ift.incremental.configuration import Configuration
from ift.incremental.log import read_evaluated
from ift.utils import get_workspace

if TYPE_CHECKING:
    import polars as pl

    from ift._types import StrPath
    from ift.incremental.evaluate import RediscoveryScore

logger = logging.getLogger(__package__)

ScoreMode_T = Literal["adjusted", "perplexity", "frequency"]
MODES: list[ScoreMode_T] = ["adjusted", "perplexity", "frequency"]
"""Scoring modes."""


class Scores(NamedTuple):
    """Scores for a sampling run."""

    found_n: int
    """The rediscovered molecules up to `top_n`."""
    found_mass: int
    """The sum of the sample frequencies of rediscovered molecules"""
    top_n: int
    """The top n."""
    top_mass: int
    """The sum of the sample frequencies of all molecule in `top_n`."""
    n_comp: int
    """The number of compared samples"""
    score_mode: ScoreMode_T
    """The score mode."""
    found_smis: str
    """Summary of the ranks and SMILES of the rediscovered molecules."""


def score_rscore(
    rscore: RediscoveryScore, top_n: int | None = None, mode: ScoreMode_T = "adjusted"
) -> Scores:
    """Get the `Scores` object for the single `RediscoveryScore` object.

    Args:
        rscore: RediscoveryScore object.
        top_n: The n top-ranking molecules.. Defaults to all available data.
        mode: The mode to use for scores.

    Returns:
        A Scores object containing relevant data.
    """
    # select the top frequency according to setting and limit to MAX_RANK_THRESHOLD
    if mode == "perplexity":
        freqs, ranks = (
            rscore.freqs_by_perp,
            {elem.rank_by_perp: elem for elem in rscore.rediscovered},
        )
    elif mode == "frequency":
        freqs, ranks = (
            rscore.freqs_by_freq,
            {elem.rank_by_freq: elem for elem in rscore.rediscovered},
        )
    elif mode == "adjusted":
        if rscore.freqs_by_adj_perp is None:
            logger.warning("No adjusted perplexity found, using perplexity")
            freqs, ranks = (
                rscore.freqs_by_perp,
                {elem.rank_by_perp: elem for elem in rscore.rediscovered},
            )
            mode = "perplexity"
        else:
            freqs, raw_ranks = (
                rscore.freqs_by_adj_perp,
                {elem.adj_rank_by_perp: elem for elem in rscore.rediscovered},
            )
            ranks = {r: elem for r, elem in raw_ranks.items() if r is not None}
            if len(ranks) != len(raw_ranks):
                raise ValueError("Some ranks are None")
    else:  # pragma: no cover
        raise ValueError(f"Invalid mode: {mode}")

    top_n = top_n or len(freqs)
    if top_n > len(freqs):
        raise ValueError(f"Scoring only up to top_n={len(freqs)} possible")

    ranks = {r: elem for r, elem in ranks.items() if r <= top_n}
    freqs = freqs[:top_n]

    # Build the scores
    return Scores(
        found_n=len(ranks),
        found_mass=sum(x.freq for x in ranks.values()),
        top_n=top_n,
        top_mass=sum(freqs),
        n_comp=rscore.holdout_size,
        score_mode=mode,
        found_smis=",".join(f"{r}>{elem.smi}" for r, elem in ranks.items()),
    )


def get_scores(
    workspace: StrPath, tag: str, top_n: int | None = None, mode: ScoreMode_T = "adjusted"
) -> list[dict[str, Any]]:
    """Reads evaluation data and computes scores.

    Args:
        workspace: Path to workspace.
        tag: Run tag.
        top_n: The n top-ranking molecules.. Defaults to all available data.
        mode: The mode to use for the scores. Defaults to "adjusted".

    Returns:
        A tuple with the configuration and the scores for each train and sampling run.
    """
    conf = Configuration.build(Path(workspace) / "runs" / tag)
    conf_dict = add_conf(conf)
    evaluated = read_evaluated(conf.evaluated_path)
    rows: list[dict[str, Any]] = []
    for tr, eval_score in evaluated.items():
        for sr, rscore in eval_score.items():
            curr = conf_dict.copy()
            curr["TRAIN_RUN"] = tr
            curr["SAMPLE_RUN"] = sr
            parsed = score_rscore(rscore, top_n, mode)
            curr["RSCORE"] = score(parsed)
            for field in parsed._fields:
                curr[field.upper()] = getattr(parsed, field)
            rows.append(curr)
    return rows


def add_conf(conf: Configuration) -> dict[str, Any]:
    """Add the configuration to the dictionary.

    Args:
        conf: Configuration object

    Returns:
        Dictionary with the configuration values.
    """
    run = conf.run
    return {
        "DATASET": run.series,
        "DATASET_SIZE": sum(len(x) for x in conf.data.values()),
        "SPLIT": run.split.value,
        "N_BOXES": run.n_boxes,
        "REP": run.rep,
        "AUGMENTATION": run.augmentation,
        "RESET_MODEL": run.last_only,
        "LAYERS": run.layers,
    }


def score(score: Scores) -> float:
    """Calculates the rediscovery score for the molecules.

    Args:
        score: The parsed score

    Returns:
        The calculated score.

    Raises:
        ValueError: If mode is not valid.
    """
    # 0: found_masses / top_masses

    found_masses_per_top_masses = score.found_mass / score.top_mass

    # 1: found_counts / top_n
    found_counts_per_top_n = score.found_n / score.top_n

    # 2: found_counts / comp
    found_count_per_comp = score.found_n / score.n_comp

    return (found_masses_per_top_masses * found_counts_per_top_n * found_count_per_comp) ** (1 / 3)  # type: ignore[no-any-return]


def truncate_results(inp: StrPath | pl.DataFrame, mode: ScoreMode_T = "adjusted") -> pl.DataFrame:
    """Truncate and group the results dataframe.

    Args:
        inp: Path to csv or pd.DataFrame.
        mode: Score mode
    """
    import polars as pl

    results_df = inp if isinstance(inp, pl.DataFrame) else pl.read_csv(Path(inp))

    results_df = results_df.filter(pl.col("SCORE_MODE") == mode)
    if results_df.is_empty():
        raise ValueError("No rows after filtering")
    results_df = results_df.drop(
        ["DATASET_SIZE", "SCORE_MODE", "FOUND_SMIS", "REP", "TRAIN_RUN", "SAMPLE_RUN"]
    )
    cols = list(results_df.columns)
    for col in ("RSCORE", "FOUND_N", "FOUND_MASS", "TOP_N", "TOP_MASS", "N_COMP"):
        cols.remove(col)

    return results_df.group_by(cols).agg(pl.all())


def score_cli(
    glob_patterns: list[str],
    n_jobs: int = DEFAULT_N_JOBS,
    top_n: int | None = None,
    mode: ScoreMode_T = "perplexity",
) -> None:
    """Scores data from multiple evaluations.

    Args:
        glob_patterns: Sequence of glob patterns to match run tags.
        n_jobs: Number of jobs to run in parallel.
        top_n: The n top-ranking molecules.
        mode: The mode to use for the scores.
    """
    import polars as pl

    workspace = get_workspace()

    all_runs: list[Path] = []
    for pattern in glob_patterns:
        all_runs.extend((workspace / "runs").glob(pattern))

    if not all_runs:
        raise ValueError("No runs found")

    # Get the run directories from the evaluated files and only keep the unique ones
    evaluated_runs: list[str] = []
    for run in set(all_runs):
        if not (run / "runs" / "evaluated.json").exists():
            logger.info("No evaluated file found for %s", run.name)
            continue
        evaluated_runs.append(run.name)

    logger.info("Found evaluated: %d", len(evaluated_runs))

    # Get the scores for all the run directories
    stored = auto_parallel(
        get_scores, ((workspace, tag, top_n, mode) for tag in evaluated_runs), n_jobs
    )

    # Convert the configurations to a DataFrame and save it
    scores_df = pl.DataFrame([x for sublist in stored for x in sublist]).unique()

    # Store the data
    (workspace / "scores").mkdir(exist_ok=True)
    now_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # noqa: DTZ005
    save_path = workspace / "scores" / f"{now_str}.csv"
    scores_df.write_csv(save_path)

    logger.info("Scores saved to %s", save_path)

    results_df = truncate_results(scores_df, mode)
    results_df = (
        results_df.with_columns(
            pl.col("RSCORE").list.mean().alias("RSCORE_MEAN"),
            pl.col("RSCORE").list.std(ddof=1).alias("RSCORE_SD"),
            pl.col("TOP_N").list.mean(),
            pl.col("N_COMP").list.mean(),
        )
        .with_columns(
            (pl.col("RSCORE_SD") / (pl.col("RSCORE").list.len() ** 0.5)).alias("RSCORE_SE")
        )
        .with_columns(
            pl.concat_str(
                [
                    pl.col("RSCORE_MEAN").round(3).cast(pl.Utf8),
                    pl.lit(" ± "),
                    pl.col("RSCORE_SE").round(3).cast(pl.Utf8),
                ]
            ).alias("MEAN ± SE")
        )
        .drop(
            "RSCORE", "RSCORE_MEAN", "RSCORE_SD", "RSCORE_SE", "FOUND_N", "FOUND_MASS", "TOP_MASS"
        )
    )
    print(f"Results for mode: {mode}")  # noqa: T201
    with pl.Config(tbl_cols=10):
        print(results_df.sort(pl.all()))  # noqa: T201
