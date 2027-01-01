"""One language rule for every REST endpoint and every kind of upload.

The request's own field first, then what the source declares about itself,
then the configured default. The route tests below are the acceptance of
issue #99: an EPUB and a PDF sent with no ``language`` field resolve to the
same language, on ``/synthesize`` and on ``/audiobook`` alike.
"""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pypdf
import pytest
from fastapi.testclient import TestClient
from pypdf.generic import NameObject, TextStringObject

from audify.api.app import app
from audify.api.language import declared_language, resolve_request_language
from tests.fixtures.books import Chapter, make_epub, write_pdf

client = TestClient(app)


def _epub(path: Path, language=None) -> Path:
    """An EPUB declaring *language* (nothing, when it is None)."""
    return make_epub(
        path,
        title="A Book",
        language=language,
        chapters=[Chapter(title="One", content="<p>Words.</p>")],
    )


def _pdf_declaring(path: Path, language: str) -> Path:
    """A PDF whose catalogue declares *language* in its document info."""
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.root_object.update({NameObject("/Lang"): TextStringObject(language)})
    with path.open("wb") as out:
        writer.write(out)
    return path


# ---------------------------------------------------------------------------
# The rule itself
# ---------------------------------------------------------------------------


def test_the_request_field_wins_over_every_declaration(tmp_path):
    """What the caller asked for is what the run narrates."""
    source = _epub(tmp_path / "book.epub", language="pt")

    assert resolve_request_language("fr", source) == "fr"


def test_an_epub_declaration_is_used_when_the_request_names_none(tmp_path):
    source = _epub(tmp_path / "book.epub", language="pt")

    assert resolve_request_language(None, source) == "pt"
    assert declared_language(source) == "pt"


def test_a_pdf_declaration_is_used_when_the_request_names_none(tmp_path):
    source = _pdf_declaring(tmp_path / "doc.pdf", "pt-BR")

    assert resolve_request_language(None, source) == "pt"


def test_the_configured_default_is_the_last_resort(tmp_path, monkeypatch):
    """A source that declares nothing gets AUDIFY_DEFAULT_LANGUAGE."""
    monkeypatch.setenv("AUDIFY_DEFAULT_LANGUAGE", "es")
    silent_epub = _epub(tmp_path / "book.epub")
    silent_pdf = write_pdf(tmp_path / "doc.pdf", ["Words."])

    assert declared_language(silent_epub) is None
    assert declared_language(silent_pdf) is None
    assert resolve_request_language(None, silent_epub) == "es"
    assert resolve_request_language(None, silent_pdf) == "es"


def test_english_is_the_default_when_nothing_is_configured(tmp_path):
    assert resolve_request_language(None, _epub(tmp_path / "book.epub")) == "en"


def test_a_file_that_cannot_be_read_declares_nothing(tmp_path):
    """The declaration is a hint, so reading it never fails a request.

    The synthesizer opens the same file next and reports what is wrong with
    it; resolving a language is not the place for that verdict.
    """
    broken = tmp_path / "book.epub"
    broken.write_bytes(b"fake epub content")

    assert declared_language(broken) is None
    assert resolve_request_language(None, broken) == "en"


def test_a_file_type_audify_does_not_narrate_declares_nothing(tmp_path):
    """Only the two types the endpoints accept are asked what they declare."""
    other = tmp_path / "notes.txt"
    other.write_text("Words.")

    assert declared_language(other) is None
    assert resolve_request_language(None, other) == "en"


@pytest.mark.parametrize("declared", ["pt-BR", "PT", "pt_BR"])
def test_a_regional_declaration_narrows_to_its_language(tmp_path, declared):
    """Audify speaks languages, not locales: ``pt-BR`` narrates as ``pt``."""
    source = _epub(tmp_path / "book.epub", language=declared)

    assert resolve_request_language(None, source) == "pt"


# ---------------------------------------------------------------------------
# The endpoints
# ---------------------------------------------------------------------------


def _synthesize_language(upload: tuple, target: str, tmp_path: Path) -> str:
    """The language ``/synthesize`` hands the synthesizer for *upload*."""
    output = tmp_path / "result.mp3"
    output.write_bytes(b"fake mp3")
    synth = MagicMock()
    synth.synthesize.return_value = output
    with patch("audify.api.app.os.remove"):
        with patch(target, return_value=synth) as synthesizer:
            response = client.post("/synthesize", files={"file": upload})
    assert response.status_code == 200
    return synthesizer.call_args.kwargs["language"]


def _audiobook_language(upload: tuple, target: str, tmp_path: Path) -> str:
    """The language ``/audiobook`` puts in the run's settings for *upload*."""
    output_dir = tmp_path / "out"
    output_dir.mkdir(exist_ok=True)
    (output_dir / "book.m4b").write_bytes(b"fake m4b")
    creator = MagicMock()
    creator.synthesize.return_value = output_dir
    with patch("audify.api.app.os.remove"):
        with patch(target, return_value=creator) as creator_class:
            response = client.post("/audiobook", files={"file": upload})
    assert response.status_code == 200
    return creator_class.call_args.kwargs["settings"].narration.language


def test_an_epub_and_a_pdf_with_no_language_field_resolve_alike(tmp_path, monkeypatch):
    """The acceptance of issue #99, on both endpoints at once.

    Neither upload declares a language, so all four runs narrate in the
    configured default. Before the fix a PDF became ``en`` whatever was
    configured, an EPUB reached ``/synthesize`` as ``None`` and an upload to
    ``/audiobook`` was resolved somewhere else again.
    """
    monkeypatch.setenv("AUDIFY_DEFAULT_LANGUAGE", "es")
    epub_bytes = _epub(tmp_path / "book.epub").read_bytes()
    pdf_bytes = write_pdf(tmp_path / "doc.pdf", ["Words."]).read_bytes()
    epub_upload = ("book.epub", io.BytesIO(epub_bytes), "application/epub+zip")
    pdf_upload = ("doc.pdf", io.BytesIO(pdf_bytes), "application/pdf")

    resolved = {
        "synthesize epub": _synthesize_language(
            epub_upload, "audify.text_to_speech.EpubSynthesizer", tmp_path
        ),
        "synthesize pdf": _synthesize_language(
            pdf_upload, "audify.text_to_speech.PdfSynthesizer", tmp_path
        ),
        "audiobook epub": _audiobook_language(
            ("book.epub", io.BytesIO(epub_bytes), "application/epub+zip"),
            "audify.convert.AudiobookEpubCreator",
            tmp_path,
        ),
        "audiobook pdf": _audiobook_language(
            ("doc.pdf", io.BytesIO(pdf_bytes), "application/pdf"),
            "audify.convert.AudiobookPdfCreator",
            tmp_path,
        ),
    }

    assert set(resolved.values()) == {"es"}, resolved


def test_an_epubs_declaration_reaches_both_endpoints(tmp_path, monkeypatch):
    """A Portuguese EPUB is narrated in Portuguese, not in the default."""
    monkeypatch.setenv("AUDIFY_DEFAULT_LANGUAGE", "en")
    epub_bytes = _epub(tmp_path / "book.epub", language="pt").read_bytes()

    synthesized = _synthesize_language(
        ("book.epub", io.BytesIO(epub_bytes), "application/epub+zip"),
        "audify.text_to_speech.EpubSynthesizer",
        tmp_path,
    )
    created = _audiobook_language(
        ("book.epub", io.BytesIO(epub_bytes), "application/epub+zip"),
        "audify.convert.AudiobookEpubCreator",
        tmp_path,
    )

    assert (synthesized, created) == ("pt", "pt")


def test_a_pdfs_declaration_reaches_both_endpoints(tmp_path, monkeypatch):
    """A PDF that declares pt-BR is narrated in Portuguese too."""
    monkeypatch.setenv("AUDIFY_DEFAULT_LANGUAGE", "en")
    pdf_bytes = _pdf_declaring(tmp_path / "doc.pdf", "pt-BR").read_bytes()

    synthesized = _synthesize_language(
        ("doc.pdf", io.BytesIO(pdf_bytes), "application/pdf"),
        "audify.text_to_speech.PdfSynthesizer",
        tmp_path,
    )
    created = _audiobook_language(
        ("doc.pdf", io.BytesIO(pdf_bytes), "application/pdf"),
        "audify.convert.AudiobookPdfCreator",
        tmp_path,
    )

    assert (synthesized, created) == ("pt", "pt")


def test_the_voices_endpoint_defaults_to_the_same_language():
    """GET /voices answers for the configured default, not for a literal."""
    from audify.utils.constants import language_default

    config = MagicMock()
    config.get_available_voices.return_value = ["voice_a"]
    with patch("audify.api.app.get_tts_config", return_value=config):
        response = client.get("/voices")

    assert response.json()["language"] == language_default()
