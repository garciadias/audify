"""Tests for the Audify REST API routes."""

import io
import logging
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from audify.api.app import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


def test_health():
    """GET /health returns 200 with status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# /providers
# ---------------------------------------------------------------------------


def test_list_providers():
    """GET /providers returns a list of provider names."""
    response = client.get("/providers")
    assert response.status_code == 200
    data = response.json()
    assert "providers" in data
    assert isinstance(data["providers"], list)
    assert len(data["providers"]) > 0


# ---------------------------------------------------------------------------
# /voices
# ---------------------------------------------------------------------------


def test_list_voices_success():
    """GET /voices returns voices for a provider."""
    mock_config = MagicMock()
    mock_config.get_available_voices.return_value = ["voice_a", "voice_b"]

    with patch("audify.api.app.get_tts_config", return_value=mock_config):
        response = client.get("/voices?provider=kokoro&language=en")

    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "kokoro"
    assert data["voices"] == ["voice_a", "voice_b"]


def test_list_voices_invalid_provider():
    """GET /voices returns 400 for unknown provider."""
    with patch("audify.api.app.get_tts_config", side_effect=ValueError("Unknown")):
        response = client.get("/voices?provider=unknown")

    assert response.status_code == 400


def test_list_voices_server_error():
    """GET /voices returns 500 on unexpected error."""
    with patch("audify.api.app.get_tts_config", side_effect=RuntimeError("boom")):
        response = client.get("/voices")

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to retrieve voices"


# ---------------------------------------------------------------------------
# /synthesize helpers
# ---------------------------------------------------------------------------


def _epub_upload(name: str = "book.epub") -> dict:
    """Return a files dict suitable for multipart upload."""
    return {"file": (name, io.BytesIO(b"fake epub content"), "application/epub+zip")}


def _pdf_upload(name: str = "doc.pdf") -> dict:
    return {"file": (name, io.BytesIO(b"fake pdf content"), "application/pdf")}


# ---------------------------------------------------------------------------
# /synthesize
# ---------------------------------------------------------------------------


def test_synthesize_epub_happy_path(tmp_path):
    """POST /synthesize with EPUB returns a FileResponse."""
    output_mp3 = tmp_path / "result.mp3"
    output_mp3.write_bytes(b"fake mp3")

    mock_synth = MagicMock()
    mock_synth.synthesize.return_value = output_mp3

    with patch("audify.api.app.os.remove"):
        with patch("audify.text_to_speech.EpubSynthesizer", return_value=mock_synth):
            response = client.post(
                "/synthesize",
                files=_epub_upload(),
                data={"voice": "af_bella", "language": "en"},
            )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/mpeg")


def test_synthesize_pdf_happy_path(tmp_path):
    """POST /synthesize with PDF returns a FileResponse."""
    output_mp3 = tmp_path / "result.mp3"
    output_mp3.write_bytes(b"fake mp3")

    mock_synth = MagicMock()
    mock_synth.synthesize.return_value = output_mp3

    with patch("audify.api.app.os.remove"):
        with patch("audify.text_to_speech.PdfSynthesizer", return_value=mock_synth):
            response = client.post(
                "/synthesize",
                files=_pdf_upload(),
                data={"voice": "af_bella", "language": "en"},
            )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/mpeg")


def test_synthesize_invalid_extension():
    """POST /synthesize rejects unsupported file types."""
    response = client.post(
        "/synthesize",
        files={"file": ("book.txt", io.BytesIO(b"text"), "text/plain")},
        data={"voice": "af_bella"},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_synthesize_server_error():
    """POST /synthesize returns 500 when synthesis raises unexpectedly."""
    mock_synth = MagicMock()
    mock_synth.synthesize.side_effect = RuntimeError("TTS crashed")

    with patch("audify.text_to_speech.EpubSynthesizer", return_value=mock_synth):
        response = client.post(
            "/synthesize",
            files=_epub_upload(),
            data={"voice": "af_bella"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == "Synthesis failed"


def test_synthesize_invalid_params():
    """POST /synthesize returns 400 when ValueError is raised."""
    mock_synth = MagicMock()
    mock_synth.synthesize.side_effect = ValueError("bad voice")

    with patch("audify.text_to_speech.EpubSynthesizer", return_value=mock_synth):
        response = client.post(
            "/synthesize",
            files=_epub_upload(),
            data={"voice": "bad_voice"},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid request parameters"


# ---------------------------------------------------------------------------
# /audiobook
# ---------------------------------------------------------------------------


def test_audiobook_epub_happy_path(tmp_path):
    """POST /audiobook with EPUB returns an M4B FileResponse."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    m4b_file = output_dir / "book.m4b"
    m4b_file.write_bytes(b"fake m4b")

    mock_creator = MagicMock()
    mock_creator.synthesize.return_value = output_dir

    with patch("audify.api.app.os.remove"):
        with patch(
            "audify.convert.AudiobookEpubCreator",
            return_value=mock_creator,
        ):
            response = client.post(
                "/audiobook",
                files=_epub_upload(),
                data={"voice": "af_bella", "language": "en"},
            )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/mp4")


def test_audiobook_graph_runs_langgraph_pipeline(tmp_path):
    """POST /audiobook with graph=true uses run_graph, not synthesize()."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "book.m4b").write_bytes(b"fake m4b")

    mock_creator = MagicMock()

    with patch("audify.api.app.os.remove"):
        with patch(
            "audify.convert.AudiobookEpubCreator",
            return_value=mock_creator,
        ):
            with patch(
                "audify.qa.graph.run_graph", return_value=output_dir
            ) as run_graph:
                response = client.post(
                    "/audiobook",
                    files=_epub_upload(),
                    data={"voice": "af_bella", "language": "en", "graph": "true"},
                )

    assert response.status_code == 200
    run_graph.assert_called_once_with(mock_creator)
    mock_creator.synthesize.assert_not_called()
    mock_creator.progress.start.assert_called_once()
    mock_creator.progress.stop.assert_called_once()


def test_audiobook_graph_defaults_off(tmp_path):
    """Without the graph field, /audiobook keeps the legacy orchestrator."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "book.m4b").write_bytes(b"fake m4b")

    mock_creator = MagicMock()
    mock_creator.synthesize.return_value = output_dir

    with patch("audify.api.app.os.remove"):
        with patch(
            "audify.convert.AudiobookEpubCreator",
            return_value=mock_creator,
        ):
            with patch("audify.qa.graph.run_graph") as run_graph:
                response = client.post(
                    "/audiobook", files=_epub_upload(), data={"voice": "af_bella"}
                )

    assert response.status_code == 200
    run_graph.assert_not_called()
    mock_creator.synthesize.assert_called_once()


def test_audiobook_pdf_happy_path(tmp_path):
    """POST /audiobook with PDF returns an M4B FileResponse."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    m4b_file = output_dir / "book.m4b"
    m4b_file.write_bytes(b"fake m4b")

    mock_creator = MagicMock()
    mock_creator.synthesize.return_value = output_dir

    with patch("audify.api.app.os.remove"):
        with patch(
            "audify.convert.AudiobookPdfCreator",
            return_value=mock_creator,
        ):
            response = client.post(
                "/audiobook",
                files=_pdf_upload(),
                data={"voice": "af_bella", "language": "en"},
            )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/mp4")


def test_audiobook_pdf_ignores_a_chapter_limit(tmp_path):
    """A PDF is one chapter, so max_chapters has nothing to cut.

    The upload is accepted and the limit is dropped, as it always has been;
    only an EPUB upload can be cut short.
    """
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "book.m4b").write_bytes(b"fake m4b")

    mock_creator = MagicMock()
    mock_creator.synthesize.return_value = output_dir

    with patch("audify.api.app.os.remove"):
        with patch(
            "audify.convert.AudiobookPdfCreator",
            return_value=mock_creator,
        ) as mock_cls:
            response = client.post(
                "/audiobook",
                files=_pdf_upload(),
                data={"max_chapters": "3"},
            )

    assert response.status_code == 200
    settings = mock_cls.call_args.kwargs["settings"]
    assert settings.scope.max_chapters is None
    assert settings.checks.confirm is False


def test_an_upload_publishes_nothing_unless_it_names_a_library_root(
    tmp_path, monkeypatch
):
    """The operator's configured root is not an upload's to publish into.

    The service reads AUDIFY_LIBRARY_ROOT nowhere: a request states where it
    publishes, or the finished M4B only comes back in the response.
    """
    monkeypatch.setenv("AUDIFY_LIBRARY_ROOT", str(tmp_path / "configured"))
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "book.m4b").write_bytes(b"fake m4b")

    mock_creator = MagicMock()
    mock_creator.synthesize.return_value = output_dir

    with patch("audify.api.app.os.remove"):
        with patch(
            "audify.convert.AudiobookEpubCreator",
            return_value=mock_creator,
        ) as mock_cls:
            response = client.post("/audiobook", files=_epub_upload())

    assert response.status_code == 200
    settings = mock_cls.call_args.kwargs["settings"]
    assert settings.publishes is False


def test_an_upload_publishes_into_the_root_it_asks_for(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIFY_LIBRARY_ROOT", str(tmp_path / "configured"))
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "book.m4b").write_bytes(b"fake m4b")

    mock_creator = MagicMock()
    mock_creator.synthesize.return_value = output_dir

    with patch("audify.api.app.os.remove"):
        with patch(
            "audify.convert.AudiobookEpubCreator",
            return_value=mock_creator,
        ) as mock_cls:
            response = client.post(
                "/audiobook",
                files=_epub_upload(),
                data={
                    "library_root": str(tmp_path / "asked"),
                    "replace_item": "true",
                },
            )

    assert response.status_code == 200
    settings = mock_cls.call_args.kwargs["settings"]
    assert settings.publishes is True
    assert settings.delivery.library_root == (tmp_path / "asked").resolve()
    assert settings.delivery.replace_item is True


def test_audiobook_no_m4b_produced(tmp_path):
    """POST /audiobook returns 500 when no M4B file is produced."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    # No .m4b file created

    mock_creator = MagicMock()
    mock_creator.synthesize.return_value = output_dir

    with patch(
        "audify.convert.AudiobookEpubCreator",
        return_value=mock_creator,
    ):
        response = client.post(
            "/audiobook",
            files=_epub_upload(),
            data={"voice": "af_bella"},
        )

    assert response.status_code == 500
    assert "no M4B" in response.json()["detail"]


def test_audiobook_server_error():
    """POST /audiobook returns 500 when creator raises unexpectedly."""
    mock_creator = MagicMock()
    mock_creator.synthesize.side_effect = RuntimeError("LLM crashed")

    with patch(
        "audify.convert.AudiobookEpubCreator",
        return_value=mock_creator,
    ):
        response = client.post(
            "/audiobook",
            files=_epub_upload(),
            data={"voice": "af_bella"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == "Audiobook creation failed"


def test_audiobook_invalid_params():
    """POST /audiobook returns 400 when ValueError is raised."""
    mock_creator = MagicMock()
    mock_creator.synthesize.side_effect = ValueError("bad language")

    with patch(
        "audify.convert.AudiobookEpubCreator",
        return_value=mock_creator,
    ):
        response = client.post(
            "/audiobook",
            files=_epub_upload(),
            data={"voice": "af_bella"},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid request parameters"


def test_audiobook_invalid_extension():
    """POST /audiobook rejects unsupported file types."""
    response = client.post(
        "/audiobook",
        files={"file": ("book.docx", io.BytesIO(b"docx"), "application/octet-stream")},
        data={"voice": "af_bella"},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_synthesize_no_output_file(tmp_path):
    """POST /synthesize returns 500 when synthesize() returns a non-existent path."""
    missing_path = tmp_path / "missing.mp3"
    # do NOT create the file

    mock_synth = MagicMock()
    mock_synth.synthesize.return_value = missing_path

    with patch("audify.text_to_speech.EpubSynthesizer", return_value=mock_synth):
        response = client.post(
            "/synthesize",
            files=_epub_upload(),
            data={"voice": "af_bella"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == "Synthesis produced no output file"


def test_metrics_exposes_request_counters():
    client.get("/providers")
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text
    assert 'handler="/providers"' in response.text


def test_metrics_excluded_from_schema():
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


def test_the_server_logs_to_the_file_it_is_given(tmp_path, monkeypatch):
    """The server keeps a rotating log file of its own.

    A command line run leaves its log in a temporary directory until its
    work folder exists; the server has no work folder, so it names the path
    it writes (AUDIFY_API_LOG_FILE) and the container mounts it.
    """
    log_file = tmp_path / "logs" / "audify.log"
    log_file.parent.mkdir()
    monkeypatch.setenv("AUDIFY_API_LOG_FILE", str(log_file))
    root_logger = logging.getLogger()
    before = list(root_logger.handlers)

    try:
        with TestClient(app):
            pass
    finally:
        for handler in [h for h in root_logger.handlers if h not in before]:
            root_logger.removeHandler(handler)
            handler.close()

    assert "Audify API starting" in log_file.read_text()
