"""Logging configuration.

Verbosity is a single integer knob so the CLI can map flags onto it:

    --quiet  -> -1  (errors only)
    default  ->  0  (warnings)
    -v       ->  1  (info)
    -vv      ->  2+ (debug, with timestamps and module names)
"""

from __future__ import annotations

import logging
import sys

LOGGER_NAME = "roughcut"

_PLAIN_FORMAT = "%(levelname)s: %(message)s"
_DEBUG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s:%(lineno)d %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def level_for_verbosity(verbosity: int) -> int:
    if verbosity <= -1:
        return logging.ERROR
    if verbosity == 0:
        return logging.WARNING
    if verbosity == 1:
        return logging.INFO
    return logging.DEBUG


def configure_logging(verbosity: int = 0) -> logging.Logger:
    """Install a stderr handler on the roughcut logger and return it.

    stdout is reserved for machine-readable output, so every log record goes
    to stderr. Repeated calls replace the handler rather than stacking.
    """
    level = level_for_verbosity(verbosity)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setLevel(level)
    if level <= logging.DEBUG:
        handler.setFormatter(logging.Formatter(_DEBUG_FORMAT, datefmt=_DATE_FORMAT))
    else:
        handler.setFormatter(logging.Formatter(_PLAIN_FORMAT))
    logger.addHandler(handler)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    if name is None or name == LOGGER_NAME:
        return logging.getLogger(LOGGER_NAME)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")
