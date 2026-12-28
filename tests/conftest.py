"""Fixtures and defaults shared by the whole suite."""

import ast
from pathlib import Path

import pytest

pytest_plugins = ["tests.fixtures.readers"]

CONSTANTS_MODULE = Path(__file__).parents[1] / "audify" / "utils" / "constants.py"


def import_time_settings(source: Path = CONSTANTS_MODULE) -> tuple[str, ...]:
    """Name every variable that ``audify.utils.constants`` reads on import.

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


# The settings above are read once, when the constants module is imported, and
# some are then captured as default arguments (LLMClient's model and URL). A
# per-test fixture runs too late for those, so they are removed here, while
# pytest loads this file and before any test module imports audify. The
# environment is restored when the session ends.
_import_time_env = pytest.MonkeyPatch()
for _name in import_time_settings():
    _import_time_env.delenv(_name, raising=False)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Give the process back the environment it was started with."""
    _import_time_env.undo()


# Variables that change what the code under test does when they are exported
# in the developer's shell. All are read at call time, so clearing them per
# test is enough; a test that wants one sets it with monkeypatch.
RUN_AFFECTING_ENV_VARS = (
    "AUDIFY_LIBRARY_ROOT",
    "AUDIFY_VERBOSE",
    "GOOGLE_BOOKS_API_KEY",
    "MOJIBAKE_THRESHOLD",
    "NONWORD_RATIO_THRESHOLD",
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
