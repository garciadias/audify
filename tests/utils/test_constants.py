"""The settings file audify falls back to, and the variable that names it."""

import logging
from pathlib import Path

import pytest

from audify.utils import constants
from audify.utils.api_keys import APIKeyManager
from tests.conftest import EMPTY_KEYS_FILE


@pytest.fixture
def named_keys_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A keys file of this test's own, in force for this test only."""
    keys = tmp_path / "run.keys"
    monkeypatch.setenv(constants.KEYS_FILE_VARIABLE, str(keys))
    return keys


def test_the_suite_reads_an_empty_keys_file() -> None:
    """Whatever is in the developer's own .keys must not reach a test."""
    assert constants.keys_file() == EMPTY_KEYS_FILE
    assert constants.keys_config() == {}


def test_the_project_file_is_read_when_no_other_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(constants.KEYS_FILE_VARIABLE, raising=False)

    assert constants.keys_file() == constants.DEFAULT_KEYS_FILE


def test_a_named_file_supplies_a_setting(named_keys_file: Path) -> None:
    """The file is read when the setting is asked for, not on import.

    audify was imported long before this line ran, so a value written now is
    read only because the file is opened on each lookup.
    """
    named_keys_file.write_text("AUDIFY_VERBOSE=true\n")

    assert constants.verbose_default() is True


def test_the_environment_beats_the_named_file(
    named_keys_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    named_keys_file.write_text("AUDIFY_LOG_LEVEL=DEBUG\n")
    monkeypatch.setenv("AUDIFY_LOG_LEVEL", "WARNING")

    assert constants.log_level_default() == logging.WARNING


def test_comments_blank_lines_and_valueless_names_are_skipped(
    named_keys_file: Path,
) -> None:
    named_keys_file.write_text(
        "# a comment\n\nOLLAMA_MODEL=magistral:24b\nNOT_A_SETTING\nEMPTY=\n"
    )

    assert constants.keys_config() == {"OLLAMA_MODEL": "magistral:24b"}


def test_a_file_that_is_not_there_leaves_every_setting_at_its_default(
    named_keys_file: Path,
) -> None:
    assert not named_keys_file.exists()

    assert constants.keys_config() == {}
    assert constants.verbose_default() is False
    assert constants.log_level_default() == logging.INFO


def test_the_api_keys_read_the_same_file(named_keys_file: Path) -> None:
    """One keys file per run, not one for settings and another for keys."""
    named_keys_file.write_text("DEEPSEEK=key-from-the-named-file\n")

    assert APIKeyManager().get_key("deepseek") == "key-from-the-named-file"
