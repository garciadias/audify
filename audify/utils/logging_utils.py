"""Shared logging utilities for audify."""

import inspect
import logging
import os
import sys
from pathlib import Path
from typing import Optional, Union

#: Every audify module logs through a child of this logger, so the level set
#: here is what makes ``logger.info`` calls reachable across the package.
LOGGER_NAME = "audify"
DEFAULT_LOG_FILE = "audify.log"
FILE_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
CONSOLE_FORMAT = "%(message)s"


def _verbose_default() -> bool:
    """Read the externally supplied verbosity default.

    AUDIFY_VERBOSE is a default for callers that do not state their own
    verbosity; audify never writes it, so a run cannot leak it to
    subprocesses or to the next test.
    """
    return os.environ.get("AUDIFY_VERBOSE", "").lower() in ("1", "true", "yes")


def _caller_module_name() -> str:
    """Return the module name of the caller of the calling function."""
    frame = inspect.currentframe()
    caller = frame.f_back.f_back if frame and frame.f_back else None
    if caller:
        return caller.f_globals.get("__name__", LOGGER_NAME)
    return LOGGER_NAME


def _stdout_handlers(logger: logging.Logger) -> list[logging.Handler]:
    """Return the handlers of *logger* that write to the current stdout."""
    return [
        handler
        for handler in logger.handlers
        if isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        and getattr(handler, "stream", None) is sys.stdout
    ]


def configure_logging(
    verbose: Optional[bool] = None,
    log_file: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
) -> None:
    """Install audify's log handlers and set the level that makes them useful.

    Writes to ``log_file`` (``audify.log`` by default) and, when verbose,
    to stdout as well. The level is set on the ``audify`` logger
    unconditionally: a fresh interpreter's root logger sits at WARNING, so
    without it every ``logger.info`` in the package is discarded and the
    log file records nothing below a warning. Safe to call repeatedly.
    """
    if verbose is None:
        verbose = _verbose_default()

    root_logger = logging.getLogger()

    if not any(isinstance(h, logging.FileHandler) for h in root_logger.handlers):
        file_handler = logging.FileHandler(Path(log_file or DEFAULT_LOG_FILE))
        file_handler.setFormatter(
            logging.Formatter(FILE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
        )
        root_logger.addHandler(file_handler)

    for handler in _stdout_handlers(root_logger):
        root_logger.removeHandler(handler)

    if verbose:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(logging.Formatter(CONSOLE_FORMAT))
        root_logger.addHandler(stream_handler)

    logging.getLogger(LOGGER_NAME).setLevel(level)


def setup_logging(module_name: Optional[str] = None) -> logging.Logger:
    """Configure logging and return a logger for the calling module."""
    configure_logging()
    return logging.getLogger(module_name or _caller_module_name())


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a logger for the given name, or the caller's module name."""
    return logging.getLogger(name or _caller_module_name())
