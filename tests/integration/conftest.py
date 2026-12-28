"""Everything in this directory needs something outside the process.

Modules here bind sockets, start threads, or talk to the docker compose
stack, so each one is marked ``integration`` on collection and the default
``-m "not integration"`` selection in pyproject.toml leaves them out. Run
them with::

    uv run pytest -m integration tests/integration
"""

from pathlib import Path

import pytest

DIRECTORY = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every test collected from this directory as ``integration``."""
    for item in items:
        if DIRECTORY in Path(item.path).resolve().parents:
            item.add_marker(pytest.mark.integration)
