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
