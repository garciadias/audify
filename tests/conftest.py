"""Fixtures and defaults shared by the whole suite."""

import ast
from pathlib import Path

import pytest

pytest_plugins = ["tests.fixtures.readers", "tests.fixtures.no_network"]

CONSTANTS_MODULE = Path(__file__).parents[1] / "audify" / "utils" / "constants.py"
EMPTY_KEYS_FILE = Path(__file__).parent / "fixtures" / "empty.keys"


def import_time_settings(source: Path = CONSTANTS_MODULE) -> tuple[str, ...]:
    """Name every variable ``audify.utils.constants`` reads from the shell.

    The names are read from the module's source, not from a list kept here, so
    a setting added to the module is cleared without anyone remembering to add
    it: every string literal passed to ``_get_config`` or
    ``_get_first_config`` counts.
    """
    names: list[str] = []
    for node in ast.walk(ast.parse(source.read_text())):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"_get_config", "_get_first_config"}
            and node.args
        ):
            for literal in ast.walk(node.args[0]):
                if isinstance(literal, ast.Constant) and isinstance(
                    literal.value, str
                ):
                    names.append(literal.value)
    return tuple(dict.fromkeys(names))


# Some of the settings above are read while the constants module is imported,
# and a few of those are then captured as default arguments. A per-test
# fixture runs too late for them, so they are removed here, while pytest loads
# this file and before any test module imports audify; the ones a run reads
# when it starts are removed with them, so no test depends on the developer's
# shell either. The environment is restored when the session ends.
_import_time_env = pytest.MonkeyPatch()
for _name in import_time_settings():
    _import_time_env.delenv(_name, raising=False)

# Settings also fall back to the keys file, which no variable can clear: a
# value in the checkout's own .keys reached the suite whatever the environment
# said. The suite reads an empty keys file instead, named here, before any
# test module imports audify. A test that wants one writes it under tmp_path
# and points AUDIFY_KEYS_FILE at it.
_import_time_env.setenv("AUDIFY_KEYS_FILE", str(EMPTY_KEYS_FILE))

# litellm resolves its model cost map over HTTPS while it is being imported,
# and audify.utils.api_config imports litellm, so collecting the suite fetched
# model_prices_and_context_window.json from raw.githubusercontent.com before a
# single test ran: whatever upstream served that minute, and about four
# seconds of connect timeouts where there is no egress. This makes litellm read
# the copy shipped in the wheel instead.
_import_time_env.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def pytest_unconfigure(config: pytest.Config) -> None:
    """Give the process back the environment it was started with."""
    _import_time_env.undo()


# Variables that change what the code under test does when they are exported
# in the developer's shell, and that a per-test fixture is early enough to
# clear; a test that wants one sets it with monkeypatch. Most are read at call
# time. STT_MOCK and STT_MOCK_TRANSCRIPT are the exception: scripts/stt_api.py
# reads them while it loads, and the module-scoped stt_module fixture sets
# them around that load. Settings that audify.utils.constants reads on import
# are a different class and are cleared above, before any test module loads
# audify at all.
RUN_AFFECTING_ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "AUDIFY_LIBRARY_ROOT",
    "AUDIFY_MAX_UPLOAD_BYTES",
    "AUDIFY_METADATA_LOOKUP",
    "AUDIFY_SKIP_TTS_PREFLIGHT",
    "AUDIFY_STRICT_TTS_PREFLIGHT",
    "AUDIFY_VERBOSE",
    "CLAUDE_API_KEY",
    "DEEPSEEK_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_BOOKS_API_KEY",
    "MOJIBAKE_THRESHOLD",
    "NONWORD_RATIO_THRESHOLD",
    "OPENAI_API_KEY",
    "QWEN_HEALTH_RETRIES",
    "QWEN_HEALTH_TIMEOUT",
    "STT_BASE_URL",
    "STT_MOCK",
    "STT_MOCK_TRANSCRIPT",
)


@pytest.fixture(autouse=True)
def clear_run_affecting_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test as if none of these variables were exported.

    An exported AUDIFY_LIBRARY_ROOT, for instance, points the publishing
    tests at the real library and makes one construction test take 55
    seconds.
    """
    for name in RUN_AFFECTING_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
