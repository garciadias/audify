"""Tests for the logging utilities module.

These exercise real loggers and real handlers. The previous suite mocked
``logging.getLogger`` and asserted on mock calls, which is how a logging
setup that discarded every INFO record stayed green (EDGE-19, bug B1).
"""

import importlib
import logging
import os
import pty
import select
import sys
import tempfile

import pytest

from audify.utils import logging_utils
from audify.utils.constants import (
    DEFAULT_LOG_FILE,
    api_log_file_default,
    third_party_log_level_default,
)
from audify.utils.logging_utils import (
    LOGGER_NAME,
    configure_logging,
    current_log_file,
    get_logger,
    relocate_log_file,
    temporary_log_file,
)
from audify.utils.progress import LINE_WIDTH


@pytest.fixture
def clean_logging():
    """Run with no handlers installed and restore the process state after.

    The session's own handlers would otherwise be inherited (and then kept),
    which hides what a call under test installed. The levels of the
    libraries audify pins are restored too, because those loggers are
    global and a test asking them for DEBUG would leave them there.
    """
    root_logger = logging.getLogger()
    audify_logger = logging.getLogger(LOGGER_NAME)
    saved_handlers = root_logger.handlers[:]
    saved_root_level = root_logger.level
    saved_audify_level = audify_logger.level
    saved_library_levels = {
        name: logging.getLogger(name).level
        for name in logging_utils.THIRD_PARTY_LOGGERS
    }

    root_logger.handlers = []
    audify_logger.setLevel(logging.NOTSET)
    try:
        yield root_logger
    finally:
        for handler in root_logger.handlers:
            handler.close()
        root_logger.handlers = saved_handlers
        root_logger.setLevel(saved_root_level)
        audify_logger.setLevel(saved_audify_level)
        for name, level in saved_library_levels.items():
            logging.getLogger(name).setLevel(level)


def _file_handlers(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if isinstance(h, logging.FileHandler)]


@pytest.fixture
def temporary_log_dir(tmp_path, monkeypatch):
    """Keep the directory a run logs into under the test's own tmp_path.

    The module remembers the directory it made, so the memory is cleared
    too: a directory an earlier test left behind is not this test's.
    """
    made = tmp_path / "run-log"
    monkeypatch.setattr(logging_utils, "_temporary_log_dir", None)

    def _mkdtemp(*_args, **_kwargs):
        made.mkdir(exist_ok=True)
        return str(made)

    monkeypatch.setattr(tempfile, "mkdtemp", _mkdtemp)
    return made


def _console_handlers(logger: logging.Logger) -> list[logging.Handler]:
    """Handlers writing to the current stderr, where the spinner also writes.

    pytest attaches its own capture handlers to the root logger, so the
    test cannot simply count every StreamHandler.
    """
    return [
        h
        for h in logger.handlers
        if isinstance(h, logging.StreamHandler)
        and not isinstance(h, logging.FileHandler)
        and getattr(h, "stream", None) is sys.stderr
    ]


class TestConfigureLogging:
    """The single entry point that installs handlers and sets the level."""

    def test_info_reaches_the_log_file(self, clean_logging, tmp_path):
        """An INFO record from an audify logger lands in the log file.

        This is bug B1: the level was lowered only when the root logger was
        NOTSET, which never happens, so the log file recorded nothing below
        a warning while the docs tell users to read it.
        """
        log_file = tmp_path / "audify.log"

        configure_logging(verbose=False, log_file=log_file)
        logging.getLogger("audify.cli").info("chapter 1 synthesized")
        for handler in _file_handlers(clean_logging):
            handler.flush()

        assert "chapter 1 synthesized" in log_file.read_text()

    def test_audify_loggers_are_enabled_for_info(self, clean_logging, tmp_path):
        """Package loggers are enabled for INFO once logging is configured."""
        assert not logging.getLogger("audify.cli").isEnabledFor(logging.INFO)

        configure_logging(verbose=False, log_file=tmp_path / "audify.log")

        assert logging.getLogger("audify.cli").isEnabledFor(logging.INFO)

    def test_verbose_adds_a_console_handler_at_info(self, clean_logging, tmp_path):
        """A verbose run also writes records to the console, on stderr.

        The progress spinner owns that stream, so records share a cursor
        with it instead of being overwritten by the next frame.
        """
        configure_logging(verbose=True, log_file=tmp_path / "audify.log")

        console_handlers = _console_handlers(clean_logging)
        assert len(console_handlers) == 1
        assert console_handlers[0].level == logging.INFO

    def test_quiet_run_removes_the_console_handler(self, clean_logging, tmp_path):
        """A quiet run leaves the console free of log records."""
        configure_logging(verbose=True, log_file=tmp_path / "audify.log")
        configure_logging(verbose=False, log_file=tmp_path / "audify.log")

        assert _console_handlers(clean_logging) == []

    def test_a_console_handler_of_the_caller_is_left_alone(
        self, clean_logging, tmp_path
    ):
        """Only the handler this module installed is removed again."""
        host_handler = logging.StreamHandler(sys.stderr)
        clean_logging.addHandler(host_handler)

        configure_logging(verbose=False, log_file=tmp_path / "audify.log")

        assert host_handler in clean_logging.handlers

    def test_a_record_clears_the_spinner_line_on_a_terminal(
        self, clean_logging, tmp_path, monkeypatch
    ):
        """On a terminal, a record blanks the spinner's line before printing.

        The spinner animates on stderr with a carriage return and no
        newline, so without this the record lands beside the current frame
        and the next frame paints over it.
        """
        read_fd, write_fd = pty.openpty()
        terminal = os.fdopen(write_fd, "w")
        monkeypatch.setattr(sys, "stderr", terminal)
        try:
            configure_logging(verbose=True, log_file=tmp_path / "audify.log")
            logging.getLogger("audify.cli").info("chapter 1 script generated")
            terminal.flush()
            readable, _, _ = select.select([read_fd], [], [], 5)
            written = os.read(read_fd, 4096).decode() if readable else ""
        finally:
            terminal.close()
            os.close(read_fd)

        assert written.startswith("\r" + " " * LINE_WIDTH + "\r")
        assert "chapter 1 script generated" in written

    def test_repeated_calls_do_not_duplicate_handlers(self, clean_logging, tmp_path):
        """Entry points may configure logging more than once."""
        configure_logging(verbose=True, log_file=tmp_path / "audify.log")
        configure_logging(verbose=True, log_file=tmp_path / "audify.log")

        assert len(_file_handlers(clean_logging)) == 1
        assert len(_console_handlers(clean_logging)) == 1

    def test_open_log_file_is_kept_when_none_is_requested(
        self, clean_logging, tmp_path, monkeypatch
    ):
        """With no file named, the caller's own log file stays in place."""
        monkeypatch.chdir(tmp_path)
        existing = logging.FileHandler(tmp_path / "existing.log")
        clean_logging.addHandler(existing)

        configure_logging(verbose=False)

        assert _file_handlers(clean_logging) == [existing]
        assert not (tmp_path / "audify.log").exists()

    def test_requested_log_file_replaces_another_destination(
        self, clean_logging, tmp_path
    ):
        """A named log file is the file that gets written.

        The handler was previously installed only when no file handler was
        open at all, so a caller that named a path got whichever file some
        earlier call had opened.
        """
        clean_logging.addHandler(logging.FileHandler(tmp_path / "existing.log"))
        requested = tmp_path / "chosen-by-caller.log"

        configure_logging(verbose=False, log_file=requested)
        logging.getLogger("audify.cli").info("chapter 1 synthesized")
        for handler in _file_handlers(clean_logging):
            handler.flush()

        assert "chapter 1 synthesized" in requested.read_text()
        assert "chapter 1 synthesized" not in (tmp_path / "existing.log").read_text()

    def test_the_same_log_file_is_not_opened_twice(self, clean_logging, tmp_path):
        """Naming the file that is already open changes nothing."""
        configure_logging(verbose=False, log_file=tmp_path / "audify.log")
        opened = _file_handlers(clean_logging)

        configure_logging(verbose=False, log_file=tmp_path / "audify.log")

        assert _file_handlers(clean_logging) == opened

    def test_verbosity_does_not_leak_into_the_environment(
        self, clean_logging, tmp_path, monkeypatch
    ):
        """Verbosity travels as an argument, not through the environment."""
        monkeypatch.delenv("AUDIFY_VERBOSE", raising=False)

        configure_logging(verbose=True, log_file=tmp_path / "audify.log")

        assert "AUDIFY_VERBOSE" not in os.environ

    def test_environment_supplies_the_default_verbosity(
        self, clean_logging, tmp_path, monkeypatch
    ):
        """An unstated verbosity falls back to AUDIFY_VERBOSE."""
        monkeypatch.setenv("AUDIFY_VERBOSE", "true")

        configure_logging(log_file=tmp_path / "audify.log")

        assert len(_console_handlers(clean_logging)) == 1

    def test_requested_level_reaches_the_log_file(self, clean_logging, tmp_path):
        """A DEBUG record lands in the file when DEBUG is what was asked for.

        Asserting only ``isEnabledFor`` would pass while the record was
        dropped by a handler or by an ancestor's level.
        """
        log_file = tmp_path / "audify.log"

        configure_logging(verbose=False, log_file=log_file, level=logging.DEBUG)
        logging.getLogger("audify.cli").debug("chapter 1 scored 0.42")
        for handler in _file_handlers(clean_logging):
            handler.flush()

        assert "chapter 1 scored 0.42" in log_file.read_text()

    def test_environment_supplies_the_default_level(
        self, clean_logging, tmp_path, monkeypatch
    ):
        """An unstated level falls back to AUDIFY_LOG_LEVEL."""
        monkeypatch.setenv("AUDIFY_LOG_LEVEL", "debug")

        configure_logging(verbose=False, log_file=tmp_path / "audify.log")

        assert logging.getLogger("audify.cli").isEnabledFor(logging.DEBUG)

    def test_numeric_environment_level_is_accepted(
        self, clean_logging, tmp_path, monkeypatch
    ):
        """AUDIFY_LOG_LEVEL also takes the numeric form logging uses."""
        monkeypatch.setenv("AUDIFY_LOG_LEVEL", str(logging.WARNING))

        configure_logging(verbose=False, log_file=tmp_path / "audify.log")

        assert not logging.getLogger("audify.cli").isEnabledFor(logging.INFO)

    def test_unknown_environment_level_is_refused(
        self, clean_logging, tmp_path, monkeypatch
    ):
        """A level nobody can honour is reported, not silently ignored."""
        monkeypatch.setenv("AUDIFY_LOG_LEVEL", "chatty")

        with pytest.raises(ValueError, match="AUDIFY_LOG_LEVEL"):
            configure_logging(verbose=False, log_file=tmp_path / "audify.log")


class TestTheRunsOwnLogFile:
    """Where a run's log starts, and where it ends up.

    With no file named, logging used to open ``audify.log`` in whatever
    directory the command was started from, so running the CLI (or the
    suite) from a checkout left a log file in it.
    """

    def test_the_default_log_file_is_in_a_temporary_directory(
        self, clean_logging, temporary_log_dir, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)

        configure_logging(verbose=False)

        assert current_log_file() == temporary_log_dir / "audify.log"
        assert not (tmp_path / "audify.log").exists()

    def test_records_follow_the_log_into_the_work_folder(
        self, clean_logging, temporary_log_dir, tmp_path
    ):
        """What was logged before the move is kept, and logging continues."""
        work_folder = tmp_path / "Test Book"
        configure_logging(verbose=False)
        logging.getLogger("audify.cli").info("settings reported")

        moved = relocate_log_file(work_folder)

        logging.getLogger("audify.cli").info("chapter 1 synthesized")
        for handler in _file_handlers(clean_logging):
            handler.flush()

        assert moved == work_folder / "audify.log"
        assert "settings reported" in moved.read_text()
        assert "chapter 1 synthesized" in moved.read_text()
        assert not (temporary_log_dir / "audify.log").exists()

    def test_a_log_already_in_the_work_folder_is_appended_to(
        self, clean_logging, temporary_log_dir, tmp_path
    ):
        """A resumed run keeps the record of the run before it."""
        work_folder = tmp_path / "Test Book"
        work_folder.mkdir()
        (work_folder / "audify.log").write_text("the earlier run\n")
        configure_logging(verbose=False)
        logging.getLogger("audify.cli").info("this run")

        moved = relocate_log_file(work_folder)

        assert moved is not None
        assert "the earlier run" in moved.read_text()
        assert "this run" in moved.read_text()

    def test_a_named_log_file_is_never_moved(
        self, clean_logging, temporary_log_dir, tmp_path
    ):
        """The REST API names its own path, so nothing relocates it."""
        named = tmp_path / "server.log"
        configure_logging(verbose=False, log_file=named)

        assert temporary_log_file() is None
        assert relocate_log_file(tmp_path / "elsewhere") is None
        assert current_log_file() == named

    def test_a_run_that_never_moved_its_log_can_report_it(
        self, clean_logging, temporary_log_dir
    ):
        configure_logging(verbose=False)

        assert temporary_log_file() == temporary_log_dir / "audify.log"

    def test_a_moved_log_is_no_longer_reported_as_left_behind(
        self, clean_logging, temporary_log_dir, tmp_path
    ):
        configure_logging(verbose=False)

        relocate_log_file(tmp_path / "Test Book")

        assert temporary_log_file() is None


class TestTheThirdPartyLevel:
    """The level of the libraries audify calls, which is its own setting.

    ``AUDIFY_LOG_LEVEL=DEBUG`` asks for audify's own reasoning; asking httpx
    and litellm for theirs at the same time is a different question, so it
    has a knob of its own.
    """

    def test_libraries_stay_at_warning_while_audify_debugs(
        self, clean_logging, tmp_path
    ):
        log_file = tmp_path / "audify.log"

        configure_logging(verbose=False, log_file=log_file, level=logging.DEBUG)
        logging.getLogger("httpx").debug("GET /audio/voices")
        logging.getLogger("audify.cli").debug("chapter 1 scored 0.42")
        for handler in _file_handlers(clean_logging):
            handler.flush()

        written = log_file.read_text()
        assert "chapter 1 scored 0.42" in written
        assert "GET /audio/voices" not in written

    def test_the_third_party_level_reaches_the_log_file(
        self, clean_logging, tmp_path
    ):
        """What a library logged lands in the file when it was asked for."""
        log_file = tmp_path / "audify.log"

        configure_logging(
            verbose=False, log_file=log_file, third_party_level=logging.DEBUG
        )
        logging.getLogger("httpx").debug("GET /audio/voices")
        logging.getLogger("litellm").debug("POST /chat/completions")
        for handler in _file_handlers(clean_logging):
            handler.flush()

        written = log_file.read_text()
        assert "GET /audio/voices" in written
        assert "POST /chat/completions" in written

    def test_the_environment_supplies_the_third_party_level(
        self, clean_logging, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("AUDIFY_THIRD_PARTY_LOG_LEVEL", "debug")

        configure_logging(verbose=False, log_file=tmp_path / "audify.log")

        assert logging.getLogger("httpx").isEnabledFor(logging.DEBUG)

    def test_the_default_leaves_libraries_at_warning(
        self, clean_logging, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("AUDIFY_THIRD_PARTY_LOG_LEVEL", raising=False)

        configure_logging(verbose=False, log_file=tmp_path / "audify.log")

        assert third_party_log_level_default() == logging.WARNING
        assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)

    def test_an_unknown_third_party_level_is_refused(
        self, clean_logging, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("AUDIFY_THIRD_PARTY_LOG_LEVEL", "chatty")

        with pytest.raises(ValueError, match="AUDIFY_THIRD_PARTY_LOG_LEVEL"):
            configure_logging(verbose=False, log_file=tmp_path / "audify.log")

    def test_a_verbose_run_shows_what_either_level_admitted(
        self, clean_logging, tmp_path
    ):
        """The console handler does not re-filter what the levels allowed."""
        configure_logging(
            verbose=True,
            log_file=tmp_path / "audify.log",
            level=logging.INFO,
            third_party_level=logging.DEBUG,
        )

        assert _console_handlers(clean_logging)[0].level == logging.DEBUG


class TestTheApiLogFileSetting:
    """The path the REST API writes, which no run relocates."""

    def test_the_default_is_the_log_file_name(self, monkeypatch):
        monkeypatch.delenv("AUDIFY_API_LOG_FILE", raising=False)

        assert api_log_file_default() == DEFAULT_LOG_FILE

    def test_the_environment_names_another_path(self, monkeypatch):
        monkeypatch.setenv("AUDIFY_API_LOG_FILE", "/var/log/audify/api.log")

        assert api_log_file_default() == "/var/log/audify/api.log"


class TestGetLogger:
    """Name resolution for ad hoc loggers."""

    def test_with_explicit_name(self):
        assert get_logger("audify.explicit").name == "audify.explicit"

    def test_detects_the_calling_module(self):
        assert get_logger().name == __name__

    def test_installs_no_handlers(self, clean_logging, tmp_path, monkeypatch):
        """Asking for a logger is not asking for a logging configuration."""
        monkeypatch.chdir(tmp_path)
        host_handler = logging.StreamHandler(sys.stdout)
        clean_logging.addHandler(host_handler)

        get_logger("audify.test_module")

        assert host_handler in clean_logging.handlers
        assert _file_handlers(clean_logging) == []
        assert logging.getLogger(LOGGER_NAME).level == logging.NOTSET


class TestImportSideEffects:
    """What an audify import is allowed to do to the importing process."""

    def test_importing_a_module_leaves_host_logging_alone(
        self, clean_logging, tmp_path, monkeypatch
    ):
        """An embedding application keeps the handlers and level it chose.

        Module level ``configure_logging()`` used to remove the host's
        console handler, pin the ``audify`` logger at INFO (which makes the
        package's own DEBUG records unreachable from the root logger) and
        open ``audify.log`` in whatever directory the host started in.
        """
        monkeypatch.chdir(tmp_path)
        host_handler = logging.StreamHandler(sys.stdout)
        clean_logging.addHandler(host_handler)

        importlib.reload(importlib.import_module("audify.prompts.manager"))

        assert host_handler in clean_logging.handlers
        assert _file_handlers(clean_logging) == []
        assert logging.getLogger(LOGGER_NAME).level == logging.NOTSET
        assert not (tmp_path / "audify.log").exists()
