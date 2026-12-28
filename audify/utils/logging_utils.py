"""Shared logging utilities for audify."""

import inspect
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Union

from audify.utils.constants import log_level_default, verbose_default
from audify.utils.progress import clear_line

#: Every audify module logs through a child of this logger, so the level set
#: here is what makes ``logger.info`` calls reachable across the package.
LOGGER_NAME = "audify"
DEFAULT_LOG_FILE = "audify.log"
FILE_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
CONSOLE_FORMAT = "%(message)s"
#: The log file rotates instead of growing without bound: the REST API runs
#: for the life of its container and writes an INFO record per chapter.
MAX_LOG_BYTES = 10 * 1024 * 1024
LOG_FILE_BACKUPS = 3


def _caller_module_name() -> str:
    """Return the module name of the caller of the calling function."""
    frame = inspect.currentframe()
    caller = frame.f_back.f_back if frame and frame.f_back else None
    if caller:
        return caller.f_globals.get("__name__", LOGGER_NAME)
    return LOGGER_NAME


def _file_handlers(logger: logging.Logger) -> list[logging.FileHandler]:
    """Return the handlers of *logger* that write to a file."""
    return [h for h in logger.handlers if isinstance(h, logging.FileHandler)]


def _install_file_handler(
    root_logger: logging.Logger, log_file: Optional[Union[str, Path]]
) -> None:
    """Point the root logger at *log_file*, replacing a stale destination.

    With no file named, a file handler the caller already installed is left
    alone and the default is opened only when there is none. With a file
    named, a handler writing somewhere else is closed and replaced, so the
    path that was accepted is the path that is written.
    """
    open_files = _file_handlers(root_logger)
    if log_file is None:
        if open_files:
            return
        requested = Path(os.path.abspath(DEFAULT_LOG_FILE))
    else:
        requested = Path(os.path.abspath(log_file))
        if any(Path(handler.baseFilename) == requested for handler in open_files):
            return
        for handler in open_files:
            root_logger.removeHandler(handler)
            handler.close()

    file_handler = RotatingFileHandler(
        requested, maxBytes=MAX_LOG_BYTES, backupCount=LOG_FILE_BACKUPS
    )
    file_handler.setFormatter(
        logging.Formatter(FILE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    )
    root_logger.addHandler(file_handler)


class _ConsoleHandler(logging.StreamHandler):
    """Write records to stderr without colliding with the progress spinner.

    The spinner animates on stderr with a carriage return and no newline
    while the creator reads, generates, synthesizes and combines, so a record
    written beside it is overwritten by the next frame. Clearing the line
    first gives the record a line of its own and lets the spinner redraw
    under it; both now share one stream, so one cursor owns the line.
    """

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    def emit(self, record: logging.LogRecord) -> None:
        if self.stream.isatty():
            clear_line(self.stream)
        super().emit(record)


def _console_handlers(logger: logging.Logger) -> list[logging.Handler]:
    """Return the console handlers *this module* installed on *logger*.

    Handlers the caller installed itself are not ours to remove.
    """
    return [h for h in logger.handlers if isinstance(h, _ConsoleHandler)]


def configure_logging(
    verbose: Optional[bool] = None,
    log_file: Optional[Union[str, Path]] = None,
    level: Optional[int] = None,
) -> None:
    """Install audify's log handlers and set the level that makes them useful.

    Writes to ``log_file`` (``audify.log`` by default) and, when verbose,
    to the console on stderr as well, where the progress spinner already
    writes, so a record and a spinner frame cannot overwrite each other.
    The level is set on the ``audify`` logger unconditionally: a fresh
    interpreter's root logger sits at WARNING, so without it every
    ``logger.info`` in the package is discarded and the log file records
    nothing below a warning. Safe to call repeatedly.

    Only an entry point calls this (the CLI from its callback, the REST API
    from its lifespan), because it reconfigures the whole process: importing
    an audify module leaves a host application's logging untouched.
    """
    if verbose is None:
        verbose = verbose_default()
    if level is None:
        level = log_level_default()

    root_logger = logging.getLogger()
    _install_file_handler(root_logger, log_file)

    for handler in _console_handlers(root_logger):
        root_logger.removeHandler(handler)

    if verbose:
        console_handler = _ConsoleHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(logging.Formatter(CONSOLE_FORMAT))
        root_logger.addHandler(console_handler)

    logging.getLogger(LOGGER_NAME).setLevel(level)


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a logger for the given name, or the caller's module name.

    Acquiring a logger configures nothing: handlers and levels belong to the
    entry point, so importing audify cannot change how the importing process
    logs.
    """
    return logging.getLogger(name or _caller_module_name())
