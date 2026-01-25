"""Provides a function to add a colored log handler to a logger."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING, Literal, TypedDict

from typing_extensions import Unpack

if TYPE_CHECKING:
    from typing import TextIO

    from colorlog import ColoredFormatter


class FormatterKwargs(TypedDict, total=False):
    """Type definition for keyword arguments for creating a colored log formatter.

    Attributes:
        include_date: If True, use the full date format (`datefmt`) for timestamps
            instead of the time-only format (`timefmt`).
        fmt: The format string for the entire log message.
        timefmt: The format string for the time part of the timestamp.
        datefmt: The format string for the full date and time, used when
            `include_date` is True.
    """

    include_date: bool
    fmt: str
    timefmt: str
    datefmt: str


def create_colored_formatter(
    include_date: bool = False,
    fmt: str = "%(log_color)s[%(levelname)-8s] %(asctime)s - %(message)s",
    timefmt: str = "%H:%M:%S",
    datefmt: str = "%Y-%m-%d %H:%M:%S",
) -> ColoredFormatter:
    """Creates a colored log formatter.

    Args:
        include_date: If True, use `datefmt`; otherwise, use `timefmt`.
        fmt: The format string for the log message.
        timefmt: The format string for the time part of the message.
        datefmt: The format string for the date and time.

    Returns:
        An instance of `colorlog.ColoredFormatter`.
    """
    from colorlog import ColoredFormatter

    return ColoredFormatter(
        fmt,
        datefmt=datefmt if include_date else timefmt,
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red",
        },
    )


def create_colored_handler(
    level: int | None = None,
    stream: TextIO = sys.stderr,
    formatter: logging.Formatter | None = None,
) -> logging.StreamHandler[TextIO]:
    """Creates a configured StreamHandler.

    Args:
        level: The logging level for the handler.
        stream: The stream to which the handler will write.
        formatter: The formatter to use. If None, a default colored formatter
            is created.

    Returns:
        A configured `logging.StreamHandler`.
    """
    if formatter is None:
        formatter = create_colored_formatter()

    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter)
    if level is not None:
        handler.setLevel(level)
    return handler


def add_colored_handler(
    logger: logging.Logger | None = None,
    level: int | None = None,
    logger_level: int | None = None,
    mode: Literal["clear", "replace"] | None = None,
    stream: TextIO = sys.stderr,
    **formatter_kwargs: Unpack[FormatterKwargs],
) -> logging.StreamHandler[TextIO]:
    """Adds a configured colored StreamHandler to a logger.

    This function simplifies the process of setting up colored logging for
    console output. It can add, replace, or clear existing handlers.

    Args:
        logger: The logger to modify. If None, the root logger is used.
        level: The logging level for the new handler.
        logger_level: If provided, sets the level of the logger itself.
        mode:
            - 'clear': Removes all existing handlers from the logger.
            - 'replace': Removes one existing StreamHandler before adding the new one.
            - None (default): Adds the new handler without removing any.
        stream: The output stream (e.g., `sys.stdout`, `sys.stderr`).
        **formatter_kwargs: Keyword arguments passed to `create_colored_formatter`,
            such as `include_date`, `fmt`, `timefmt`, or `datefmt`.

    Returns:
        The newly created and added `logging.StreamHandler`.

    Raises:
        ValueError: If `mode` is 'replace' and the logger has more than one
            `StreamHandler`.
    """
    target_logger = logger or logging.getLogger()

    if logger_level is not None:
        target_logger.setLevel(logger_level)

    if mode == "clear":
        # In-place clear of the handlers list
        for h in target_logger.handlers[:]:
            h.close()
            target_logger.removeHandler(h)
    elif mode == "replace":
        # Find and replace a single StreamHandler
        stream_handlers = [
            h for h in target_logger.handlers if isinstance(h, logging.StreamHandler)
        ]
        if len(stream_handlers) > 1:
            raise ValueError(
                f"Cannot replace handler: logger '{target_logger.name}' has more than one StreamHandler."  # noqa: E501
            )
        if len(stream_handlers) == 1:  # pragma: no branch
            h = stream_handlers[0]
            h.close()
            target_logger.removeHandler(h)

    formatter = create_colored_formatter(**formatter_kwargs)
    handler = create_colored_handler(level=level, stream=stream, formatter=formatter)
    target_logger.addHandler(handler)

    return handler
