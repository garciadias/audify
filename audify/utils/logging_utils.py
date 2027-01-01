"""Shared logging utilities for audify."""

import contextlib
import inspect
import logging
import os
import shutil
import sys
import tempfile
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Union

from audify.utils.constants import (
    DEFAULT_LOG_FILE,
    log_level_default,
    third_party_log_level_default,
    verbose_default,
)
from audify.utils.progress import clear_line

#: Every audify module logs through a child of this logger, so the level set
#: here is what makes ``logger.info`` calls reachable across the package.
LOGGER_NAME = "audify"
#: Libraries noisy enough to pin by name: these set a level on their own
#: logger, so the root logger's level alone would not reach them.
THIRD_PARTY_LOGGERS = ("litellm", "httpx", "urllib3")
FILE_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
CONSOLE_FORMAT = "%(message)s"
#: The log file rotates instead of growing without bound: the REST API runs
#: for the life of its container and writes an INFO record per chapter.
MAX_LOG_BYTES = 10 * 1024 * 1024
LOG_FILE_BACKUPS = 3

#: Where a run logs until it has a work folder; see :func:`_temporary_log_path`.
_temporary_log_dir: Optional[Path] = None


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


def _new_file_handler(path: Path) -> RotatingFileHandler:
    """A rotating handler writing audify's file format to *path*."""
    file_handler = RotatingFileHandler(
        path, maxBytes=MAX_LOG_BYTES, backupCount=LOG_FILE_BACKUPS
    )
    file_handler.setFormatter(
        logging.Formatter(FILE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    )
    return file_handler


def _temporary_log_path() -> Path:
    """The default log file, in a temporary directory of its own.

    A run cannot name its log file when logging is configured: the work
    folder is named by the creator, from the title of the book, several
    steps later. Writing to the directory the command was started from made
    a run depend on where it was started, so the log starts here and
    :func:`relocate_log_file` moves it into the work folder once there is
    one. The directory is made once per process, so a second call to
    :func:`configure_logging` keeps the same file.
    """
    global _temporary_log_dir
    if _temporary_log_dir is None:
        _temporary_log_dir = Path(tempfile.mkdtemp(prefix="audify-log-"))
    return _temporary_log_dir / DEFAULT_LOG_FILE


def current_log_file() -> Optional[Path]:
    """The file log records are being written to, when there is one."""
    handlers = _file_handlers(logging.getLogger())
    return Path(handlers[0].baseFilename) if handlers else None


def temporary_log_file() -> Optional[Path]:
    """The log's path while it still sits in its temporary directory.

    ``None`` once the log has been moved into a work folder, and for a
    caller that named a path of its own (the REST API), so an entry point
    can report a log a run left behind.
    """
    current = current_log_file()
    if current is not None and current.parent == _temporary_log_dir:
        return current
    return None


def relocate_log_file(destination_dir: Union[str, Path]) -> Optional[Path]:
    """Move the run's log into *destination_dir* and keep logging there.

    Returns the new path, or ``None`` when there is nothing to move: the log
    already lives where its caller asked for it, or no file handler is
    installed. A log already in the destination (a resumed run) is appended
    to, so the record of the earlier run is kept.
    """
    global _temporary_log_dir
    source = temporary_log_file()
    if source is None:
        return None

    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / source.name

    root_logger = logging.getLogger()
    for handler in _file_handlers(root_logger):
        if Path(handler.baseFilename) == source:
            root_logger.removeHandler(handler)
            handler.close()

    if destination.exists():
        with open(destination, "a") as kept, open(source) as moved:
            kept.write(moved.read())
        source.unlink()
    else:
        shutil.move(str(source), str(destination))
    # Empty unless the log rotated before the move, in which case the
    # backups stay where they are and the directory is left alone.
    with contextlib.suppress(OSError):
        source.parent.rmdir()
    _temporary_log_dir = None

    root_logger.addHandler(_new_file_handler(destination))
    return destination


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
        requested = _temporary_log_path()
    else:
        requested = Path(os.path.abspath(log_file))
        if any(Path(handler.baseFilename) == requested for handler in open_files):
            return
        for handler in open_files:
            root_logger.removeHandler(handler)
            handler.close()

    root_logger.addHandler(_new_file_handler(requested))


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
    third_party_level: Optional[int] = None,
) -> None:
    """Install audify's log handlers and set the levels that make them useful.

    Writes to ``log_file`` (a file in a temporary directory by default, which
    :func:`relocate_log_file` moves into the work folder) and, when verbose,
    to the console on stderr as well, where the progress spinner already
    writes, so a record and a spinner frame cannot overwrite each other.

    Two levels, because the two questions are different: ``level`` is set on
    the ``audify`` logger unconditionally (a fresh interpreter's root logger
    sits at WARNING, so without it every ``logger.info`` in the package is
    discarded and the log file records nothing below a warning), while
    ``third_party_level`` is set on the root logger, and on the libraries
    that pin their own level, so asking audify for DEBUG does not also ask
    httpx for every request header. Safe to call repeatedly.

    Only an entry point calls this (the CLI from its callback, the REST API
    from its lifespan), because it reconfigures the whole process: importing
    an audify module leaves a host application's logging untouched.
    """
    if verbose is None:
        verbose = verbose_default()
    if level is None:
        level = log_level_default()
    if third_party_level is None:
        third_party_level = third_party_log_level_default()

    root_logger = logging.getLogger()
    _install_file_handler(root_logger, log_file)

    for handler in _console_handlers(root_logger):
        root_logger.removeHandler(handler)

    if verbose:
        console_handler = _ConsoleHandler()
        # Whatever either level admitted belongs on the console too, so the
        # handler does not filter out the records the levels just allowed.
        console_handler.setLevel(min(level, third_party_level))
        console_handler.setFormatter(logging.Formatter(CONSOLE_FORMAT))
        root_logger.addHandler(console_handler)

    logging.getLogger(LOGGER_NAME).setLevel(level)
    root_logger.setLevel(third_party_level)
    for name in THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(third_party_level)


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a logger for the given name, or the caller's module name.

    Acquiring a logger configures nothing: handlers and levels belong to the
    entry point, so importing audify cannot change how the importing process
    logs.
    """
    return logging.getLogger(name or _caller_module_name())
