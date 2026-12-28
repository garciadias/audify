"""The suite's own isolation from the developer's shell."""

import os
import subprocess
import sys
from pathlib import Path

from tests.conftest import import_time_settings

REPO = Path(__file__).parents[1]


def test_import_time_settings_are_read_from_the_constants_module(
    tmp_path: Path,
) -> None:
    source = tmp_path / "constants.py"
    source.write_text(
        'A = _get_config("OLLAMA_MODEL", "magistral:24b")\n'
        'B = _get_first_config(("TTS_API_URL", "KOKORO_API_URL"), "x")\n'
        'C = os.getenv("NOT_A_SETTING")\n'
        'D = _get_config("OLLAMA_MODEL")\n'
    )

    assert import_time_settings(source) == (
        "OLLAMA_MODEL",
        "TTS_API_URL",
        "KOKORO_API_URL",
    )


def test_the_real_constants_module_yields_the_llm_settings() -> None:
    names = import_time_settings()

    assert {"OLLAMA_MODEL", "OLLAMA_API_URL", "TTS_API_URL"} <= set(names)


def test_an_exported_model_does_not_change_the_llm_client_defaults() -> None:
    """A model exported in the shell is captured on import, so pin it end to end.

    The default model is a default argument of LLMClient, evaluated when the
    module loads; only a pytest session started with the variable exported
    shows whether the suite removes it early enough.
    """
    env = {**os.environ, "OLLAMA_MODEL": "llama3.1", "OLLAMA_API_URL": "http://x:1"}
    target = "tests/test_audiobook_creator.py::TestLLMClient::test_init_default_values"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--no-cov",
            target,
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout[-2000:]


def test_a_keys_file_in_the_environment_does_not_reach_the_suite(
    tmp_path: Path,
) -> None:
    """Every setting falls back to the keys file, so the suite names its own.

    The variable is exported for the child session here; the suite's own
    conftest must override it before any test module imports audify, or a
    model named in a keys file decides what the test below sees.
    """
    keys = tmp_path / ".keys"
    keys.write_text("OLLAMA_MODEL=llama3.1\nOLLAMA_API_URL=http://x:1\n")
    env = {**os.environ, "AUDIFY_KEYS_FILE": str(keys)}
    target = "tests/test_audiobook_creator.py::TestLLMClient::test_init_default_values"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--no-cov",
            target,
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout[-2000:]


_SWALLOWS_THE_CONNECTION_ERROR = """
import socket

import pytest


{marker}
def test_reaches_a_socket():
    connection = socket.socket()
    try:
        connection.connect(("127.0.0.1", 9))
    except OSError:
        pass
    finally:
        connection.close()
"""


def _probe_session(directory: Path, marker: str) -> subprocess.CompletedProcess:
    """Run one throwaway test under the no-network guard and nothing else.

    The probe runs against its own ini file so the project's addopts and
    coverage settings do not reach it; only the guard plugin is loaded.
    """
    (directory / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n"
        "    integration: needs something outside the process\n"
    )
    probe = directory / "test_probe.py"
    probe.write_text(_SWALLOWS_THE_CONNECTION_ERROR.format(marker=marker))

    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.fixtures.no_network",
            "-c",
            str(directory / "pytest.ini"),
            str(probe),
        ],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_a_connection_fails_the_test_that_opened_it(tmp_path: Path) -> None:
    """Swallowing the connection error must not hide the connection.

    This is how the speech endpoint leak stayed invisible: the caller treats a
    failed connection as "provider unavailable" and the test still passes.
    """
    result = _probe_session(tmp_path, marker="")

    assert result.returncode != 0, result.stdout[-2000:]
    assert "opened a connection" in result.stdout


def test_the_guard_leaves_the_integration_marker_alone(tmp_path: Path) -> None:
    """Tests under tests/integration bind and call real sockets on purpose."""
    result = _probe_session(tmp_path, marker="@pytest.mark.integration")

    assert result.returncode == 0, result.stdout[-2000:]
