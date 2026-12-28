"""Unit tests for :mod:`audify.qa.stt`.

The client is driven through a ``requests.post`` double, so these tests
cover the form fields, the retry policy, and the 4xx versus 5xx branching
without binding a socket or sleeping. The same branches are exercised over
a real loopback socket in ``tests/integration/test_stt_client_http.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from audify.qa.stt import (
    FakeSTTClient,
    STTClient,
    STTServiceError,
    WhisperSTTClient,
)

NOT_JSON = object()
"""Marker payload whose ``json()`` call raises, as a non-JSON body does."""


@pytest.fixture
def wav_file(tmp_path: Path) -> Path:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfake-payload")
    return audio


class _Response:
    """The part of ``requests.Response`` that the client reads."""

    def __init__(self, status_code: int, payload: Any, text: str = "") -> None:
        self.status_code = status_code
        self.text = text
        self._payload = payload

    def json(self) -> Any:
        if self._payload is NOT_JSON:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return self._payload


@pytest.fixture
def post_double(
    monkeypatch: pytest.MonkeyPatch,
) -> "tuple[list[_Response], list[dict], type[_Response]]":
    """Replace ``requests.post`` with a scripted double.

    A test appends responses to the first list before calling the client;
    the i-th POST gets the i-th response (the last one repeats). Calls are
    recorded in the second list. ``time.sleep`` is neutralised so the retry
    backoff costs nothing.
    """
    responses: list[_Response] = []
    calls: list[dict] = []

    def fake_post(url: str, **kwargs: Any) -> _Response:
        calls.append({"url": url, **kwargs})
        if not responses:
            raise AssertionError("no response scripted for this call")
        return responses[min(len(calls) - 1, len(responses) - 1)]

    monkeypatch.setattr("audify.qa.stt.requests.post", fake_post)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    return responses, calls, _Response


def test_protocol_membership() -> None:
    """WhisperSTTClient and FakeSTTClient are both ``STTClient`` instances."""
    assert isinstance(
        WhisperSTTClient(base_url="http://localhost:8888"), STTClient
    )
    assert isinstance(FakeSTTClient("hello"), STTClient)


def test_transcribe_returns_text(post_double, wav_file: Path) -> None:
    responses, calls, response = post_double
    responses.append(
        response(200, {"text": "hello world", "language": "en", "duration_s": 1.0})
    )

    client = WhisperSTTClient(base_url="http://stt:8888", timeout_s=5.0)
    assert client.transcribe(wav_file, language="en") == "hello world"

    assert len(calls) == 1
    assert calls[0]["url"] == "http://stt:8888/transcribe"
    assert calls[0]["timeout"] == 5.0
    assert calls[0]["files"]["audio"][0] == "clip.wav"


def test_transcribe_passes_start_end_language_form_fields(
    post_double, wav_file: Path
) -> None:
    responses, calls, response = post_double
    responses.append(response(200, {"text": "ok"}))

    client = WhisperSTTClient(base_url="http://stt:8888")
    client.transcribe(wav_file, start_s=1.5, end_s=11.5, language="fr")

    assert calls[0]["data"] == {
        "start_s": "1.500000",
        "end_s": "11.500000",
        "language": "fr",
    }


def test_transcribe_omits_unset_form_fields(post_double, wav_file: Path) -> None:
    responses, calls, response = post_double
    responses.append(response(200, {"text": "ok"}))

    WhisperSTTClient(base_url="http://stt:8888").transcribe(wav_file)

    assert calls[0]["data"] == {}


def test_retries_on_5xx_then_succeeds(post_double, wav_file: Path) -> None:
    responses, calls, response = post_double
    responses.extend(
        [
            response(503, {}, text="model loading"),
            response(500, {}, text="transient"),
            response(200, {"text": "third time lucky"}),
        ]
    )

    client = WhisperSTTClient(base_url="http://stt:8888", max_retries=3)
    assert client.transcribe(wav_file) == "third time lucky"
    assert len(calls) == 3


def test_does_not_retry_on_4xx(post_double, wav_file: Path) -> None:
    responses, calls, response = post_double
    responses.append(response(400, {}, text="bad offsets"))

    client = WhisperSTTClient(base_url="http://stt:8888", max_retries=3)
    with pytest.raises(STTServiceError, match="400"):
        client.transcribe(wav_file, start_s=10.0, end_s=5.0)

    assert len(calls) == 1, "client must not retry 4xx"


def test_non_json_200_body_raises_service_error(
    post_double, wav_file: Path
) -> None:
    responses, _, response = post_double
    # A 200 with a body that is not valid JSON must surface as
    # STTServiceError rather than a raw decode error.
    responses.append(response(200, NOT_JSON, text="<html>not json</html>"))

    client = WhisperSTTClient(base_url="http://stt:8888")
    with pytest.raises(STTServiceError, match="non-JSON"):
        client.transcribe(wav_file)


def test_non_dict_200_body_raises_service_error(
    post_double, wav_file: Path
) -> None:
    responses, _, response = post_double
    # A 200 whose JSON body is not an object (e.g. a list) is also invalid.
    responses.append(response(200, ["unexpected", "list"]))

    client = WhisperSTTClient(base_url="http://stt:8888")
    with pytest.raises(STTServiceError, match="unexpected payload type"):
        client.transcribe(wav_file)


def test_raises_service_error_after_exhausted_retries(
    post_double, wav_file: Path
) -> None:
    responses, calls, response = post_double
    responses.append(response(502, {}, text="bad gateway"))

    client = WhisperSTTClient(base_url="http://stt:8888", max_retries=3)
    with pytest.raises(STTServiceError, match="after 3 attempts"):
        client.transcribe(wav_file)

    assert len(calls) == 3


def test_missing_text_key_yields_empty_transcript(
    post_double, wav_file: Path
) -> None:
    responses, _, response = post_double
    responses.append(response(200, {"language": "en"}))

    client = WhisperSTTClient(base_url="http://stt:8888")
    assert client.transcribe(wav_file) == ""


def test_raises_filenotfound_for_missing_audio(tmp_path: Path) -> None:
    client = WhisperSTTClient(base_url="http://localhost:1", timeout_s=1.0)
    with pytest.raises(FileNotFoundError):
        client.transcribe(tmp_path / "does-not-exist.wav")


def test_fake_client_returns_canned_transcripts(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"\x00")

    fake = FakeSTTClient(["head text", "tail text"])
    assert fake.transcribe(audio, start_s=0.0, end_s=10.0) == "head text"
    assert fake.transcribe(audio, start_s=50.0, end_s=60.0) == "tail text"

    with pytest.raises(AssertionError):
        fake.transcribe(audio)

    assert fake.calls[0]["start_s"] == 0.0
    assert fake.calls[1]["end_s"] == 60.0


def test_fake_client_callable_form(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"\x00")

    def transcript_fn(**kwargs: object) -> str:
        return f"window {kwargs['start_s']}-{kwargs['end_s']}"

    fake = FakeSTTClient(transcript_fn)
    assert fake.transcribe(audio, start_s=0.0, end_s=10.0) == "window 0.0-10.0"


def test_fake_client_static_string(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"\x00")

    fake = FakeSTTClient("always the same")
    assert fake.transcribe(audio) == "always the same"
    assert fake.transcribe(audio, language="fr") == "always the same"
