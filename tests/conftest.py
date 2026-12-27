"""Fixtures and defaults shared by the whole suite."""

import pytest

pytest_plugins = ["tests.fixtures.readers"]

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
