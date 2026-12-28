"""Refuse, and report, any connection a test in the fast selection opens.

The fast selection is meant to run with nothing listening and no egress, so a
test that reaches a socket is a defect even when it passes: three tests sent
``GET /v1/models``, ``GET /v1/audio/voices`` and ``POST /v1/audio/speech`` to
whatever ``TTS_API_URL`` pointed at, and said nothing, because the default is
``http://localhost:8887/v1``, the port ``task up`` publishes.

Tests under ``tests/integration`` carry the ``integration`` marker, which this
fixture honours: they bind real sockets on purpose.
"""

import socket
from typing import Any, Iterator

import pytest


@pytest.fixture(autouse=True)
def no_network(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Make an outbound connection raise, and fail the test that tried.

    Raising alone is not enough: the callers that reach the speech API treat a
    connection error as "provider unavailable" and carry on, so the attempt is
    also recorded and reported after the test body, where no ``except`` can
    swallow it.
    """
    if request.node.get_closest_marker("integration"):
        yield
        return

    attempted: list[str] = []

    def refuse(self: socket.socket, address: Any, *args: Any, **kwargs: Any) -> None:
        attempted.append(repr(address))
        raise OSError(f"the fast test selection does not use the network: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)

    yield

    if attempted:
        pytest.fail(
            "this test opened a connection, so it depends on what is listening: "
            + ", ".join(dict.fromkeys(attempted))
            + ". Patch the boundary (requests.get, requests.post) instead, or "
            "mark the test integration and move it to tests/integration."
        )
