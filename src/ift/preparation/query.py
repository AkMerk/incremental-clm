"""Helper functions to render a templated query and run it on a SQLite database."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ift._types import StrPath
    from ift.setup import TargetInfo


logger = logging.getLogger(__package__)


def adjust_query(
    query: str, like: str | Sequence[str] | None, notlike: str | Sequence[str] | None
) -> str:
    """Adjusts a SQL query by rendering Jinja templates with LIKE/NOT LIKE clauses.

    Args:
        query: SQL query string, potentially containing Jinja templates.
        like: String or list of strings for the LIKE clause.
        notlike: String or list of strings for the NOT LIKE clause.

    Returns:
        The adjusted SQL query with rendered template.

    Raises:
        ValueError: If `like` is None while `notlike` is not, or a Jinja template
            is present but no `like` is provided,
            or `like` is missing and a template is present.
        ValueError: If a quote is present in like/notlike
    """
    import jinja2

    if like is None and notlike is not None:
        raise ValueError("like cannot be None, when notlike is not None")

    match_jinja = re.search(r"({{.*}})|({%.*%})", query)
    if not match_jinja:
        if like:
            raise ValueError(f"Could not find jinja template in {query}")
        return query

    if not like:
        raise ValueError("Like needed for jinja template")

    if isinstance(like, str):
        like = [like]

    if isinstance(notlike, str):
        notlike = [notlike]

    def _noquotes(x: Sequence[str] | None) -> Sequence[str] | None:
        """Checks if quotes are present and raise an error."""
        if not x:
            return None
        if any('"' in elem for elem in x):
            raise ValueError("No quotes supported in like/notlike")
        return x

    return jinja2.Template(query).render(like=_noquotes(like), notlike=_noquotes(notlike))


def grab_data(
    query_path: StrPath, save_path: StrPath, db_path: StrPath, param: TargetInfo | None
) -> None:
    """Grabs data from a database using a SQL query, and save it to a csv file.

    Args:
        query_path: Path to the SQL query file.
        save_path: Path to save the results to.
        db_path: Path to the SQLite database.
        param: Object with like and notlike attributes.
    """
    from ift.external.simple_io import execute_query

    if param:
        like, notlike = param.like, param.notlike
    else:
        like, notlike = None, None

    query_str = Path(query_path).read_text()
    adjusted_query = adjust_query(query_str, like, notlike)

    logger.debug("Query: %s", adjusted_query)

    query_df = execute_query(f"duckdb:///{db_path}", adjusted_query)

    query_df.write_csv(Path(save_path))


__all__ = ["adjust_query", "grab_data"]
