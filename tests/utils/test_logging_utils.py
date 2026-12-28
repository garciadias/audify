"""Tests for the logging utilities module.

These exercise real loggers and real handlers. The previous suite mocked
``logging.getLogger`` and asserted on mock calls, which is how a logging
setup that discarded every INFO record stayed green (EDGE-19, bug B1).
"""

import importlib
import logging
import os
import sys

import pytest

from audify.utils.logging_utils import (
    LOGGER_NAME,
    configure_logging,
    get_logger,
)


@pytest.fixture
def clean_logging():
    """Run with no handlers installed and restore the process state after.

    The session's own handlers would otherwise be inherited (and then kept),
    which hides what a call under test installed.
    """
    root_logger = logging.getLogger()
    audify_logger = logging.getLogger(LOGGER_NAME)
    saved_handlers = root_logger.handlers[:]
    saved_root_level = root_logger.level
    saved_audify_level = audify_logger.level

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


def _file_handlers(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if isinstance(h, logging.FileHandler)]


def _stream_handlers(logger: logging.Logger) -> list[logging.Handler]:
    """Handlers writing to the current stdout, as configure_logging sees them.

    pytest attaches its own capture handlers to the root logger, so the
    test cannot simply count every StreamHandler.
    """
    return [
        h
        for h in logger.handlers
        if isinstance(h, logging.StreamHandler)
        and not isinstance(h, logging.FileHandler)
        and getattr(h, "stream", None) is sys.stdout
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

    def test_verbose_adds_a_stdout_handler_at_info(self, clean_logging, tmp_path):
        """A verbose run also writes records to stdout."""
        configure_logging(verbose=True, log_file=tmp_path / "audify.log")

        stream_handlers = _stream_handlers(clean_logging)
        assert len(stream_handlers) == 1
        assert stream_handlers[0].level == logging.INFO

    def test_quiet_run_removes_the_stdout_handler(self, clean_logging, tmp_path):
        """A quiet run leaves the console free of log records."""
        configure_logging(verbose=True, log_file=tmp_path / "audify.log")
        configure_logging(verbose=False, log_file=tmp_path / "audify.log")

        assert _stream_handlers(clean_logging) == []

    def test_repeated_calls_do_not_duplicate_handlers(self, clean_logging, tmp_path):
        """Entry points may configure logging more than once."""
        configure_logging(verbose=True, log_file=tmp_path / "audify.log")
        configure_logging(verbose=True, log_file=tmp_path / "audify.log")

        assert len(_file_handlers(clean_logging)) == 1
        assert len(_stream_handlers(clean_logging)) == 1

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

        assert len(_stream_handlers(clean_logging)) == 1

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
