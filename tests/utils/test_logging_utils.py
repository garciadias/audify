"""Tests for the logging utilities module.

These exercise real loggers and real handlers. The previous suite mocked
``logging.getLogger`` and asserted on mock calls, which is how a logging
setup that discarded every INFO record stayed green (EDGE-19, bug B1).
"""

import logging
import os
import sys

import pytest

from audify.utils.logging_utils import (
    LOGGER_NAME,
    configure_logging,
    get_logger,
    setup_logging,
)


@pytest.fixture
def clean_logging():
    """Run with no handlers installed and restore the process state after.

    The audify package configures logging on import, so without this the
    tests would inherit (and then keep) the session's handlers.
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

    def test_existing_file_handler_is_kept(self, clean_logging, tmp_path):
        """A log file that is already open is not opened a second time."""
        existing = logging.FileHandler(tmp_path / "existing.log")
        clean_logging.addHandler(existing)

        configure_logging(verbose=False, log_file=tmp_path / "audify.log")

        assert _file_handlers(clean_logging) == [existing]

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

    def test_custom_level_is_applied(self, clean_logging, tmp_path):
        """The caller can ask for a level other than INFO."""
        configure_logging(
            verbose=False, log_file=tmp_path / "audify.log", level=logging.DEBUG
        )

        assert logging.getLogger("audify.cli").isEnabledFor(logging.DEBUG)


class TestSetupLogging:
    """The helper modules use to get their logger."""

    def test_returns_logger_for_explicit_module_name(
        self, clean_logging, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)

        logger = setup_logging(module_name="audify.test_module")

        assert logger.name == "audify.test_module"

    def test_detects_the_calling_module(self, clean_logging, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        logger = setup_logging()

        assert logger.name == __name__

    def test_configures_logging(self, clean_logging, tmp_path, monkeypatch):
        """Importing a module is enough to get a usable log file."""
        monkeypatch.chdir(tmp_path)

        setup_logging(module_name="audify.test_module")

        assert len(_file_handlers(clean_logging)) == 1
        assert logging.getLogger("audify.test_module").isEnabledFor(logging.INFO)


class TestGetLogger:
    """Name resolution for ad hoc loggers."""

    def test_with_explicit_name(self):
        assert get_logger("audify.explicit").name == "audify.explicit"

    def test_detects_the_calling_module(self):
        assert get_logger().name == __name__
