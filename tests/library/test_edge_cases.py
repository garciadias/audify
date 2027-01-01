"""Error and edge branches of library publishing, overrides and catalogues."""

import io
import json
import logging
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from audify.audiobook_creator import AudiobookCreator
from audify.library import catalogue
from audify.library.catalogue import (
    CatalogueRecord,
    GoogleBooks,
    OpenLibrary,
    default_catalogues,
    enrich_from_catalogues,
    fetch_cover,
    http_fetch,
    lookup_enabled,
)
from audify.library.identity import ItemIdentity
from audify.library.metadata import BookMetadata, SeriesEntry
from audify.library.override import apply_override, load_override
from audify.library.publish import (
    MANIFEST,
    find_library_item,
    publish_item,
    read_manifest,
)
from audify.readers.pdf import PdfReader
from tests.fixtures.creators import make_creator, tiny_epub
from tests.fixtures.publishing import make_request


def _file(path: Path, content: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _meta(**kw: Any) -> BookMetadata:
    base: dict[str, Any] = {"title": "T", "authors": ["A"]}
    base.update(kw)
    return BookMetadata(**base)


# --- publish -------------------------------------------------------------


def test_no_audio_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="No audio"):
        publish_item(make_request(tmp_path, _meta(), []))


def test_read_manifest_missing_broken_or_not_an_object(tmp_path):
    assert read_manifest(tmp_path) is None
    (tmp_path / MANIFEST).write_text("{broken")
    assert read_manifest(tmp_path) is None
    (tmp_path / MANIFEST).write_text("[1, 2]")
    assert read_manifest(tmp_path) is None


def test_find_skips_hidden_folders_and_manifests_without_identity(tmp_path):
    identity = ItemIdentity("v1:k", task="book")
    hidden = tmp_path / ".audify-publishing-x"
    _file(hidden / MANIFEST, json.dumps({"identity": identity.to_json()}).encode())
    _file(tmp_path / "A" / "T" / MANIFEST, json.dumps({"identity": None}).encode())
    assert find_library_item(tmp_path, identity) is None
    assert find_library_item(tmp_path / "missing", identity) is None


def test_republish_keeps_files_audify_did_not_write(tmp_path):
    root = tmp_path / "lib"
    identity = ItemIdentity("v1:k", task="book")
    item = publish_item(
        make_request(
            root, _meta(), [_file(tmp_path / "a.m4b", b"1")], book_key=identity.book_key
        )
    )
    # The user drops their own cover in; Audify now also has one to publish.
    (item / "cover.jpg").write_bytes(b"mine")
    publish_item(
        make_request(
            root,
            _meta(),
            [_file(tmp_path / "b.m4b", b"2")],
            cover=_file(tmp_path / "c.jpg", b"audify"),
            book_key=identity.book_key,
        )
    )
    assert (item / "cover.jpg").read_bytes() == b"mine"


def test_failed_publish_tolerates_a_parent_that_cannot_be_removed(tmp_path):
    root = tmp_path / "lib"
    with (
        patch("audify.library.publish.os.rename", side_effect=OSError("boom")),
        patch.object(Path, "rmdir", side_effect=OSError("busy")),
        pytest.raises(OSError, match="boom"),
    ):
        publish_item(make_request(root, _meta(), [_file(tmp_path / "a.m4b")]))
    assert not list(root.glob(".audify-publishing-*"))


# --- override ------------------------------------------------------------


def test_override_that_is_not_an_object_is_ignored(tmp_path):
    path = _file(tmp_path / "o.json", b'["title"]')
    assert load_override(path) is None


def test_override_series_forms_and_cleared_lists():
    meta = apply_override(
        _meta(genres=["G"]),
        {
            "series": [{"name": "Saga", "sequence": 3}, "Plain", {"nope": 1}],
            "genres": None,
        },
    )
    assert meta.series == [SeriesEntry("Saga", "3"), SeriesEntry("Plain")]
    assert meta.genres == []


def test_override_single_series_string():
    meta = apply_override(_meta(), {"series": "Saga #1.5"})
    assert meta.series == [SeriesEntry("Saga", "1.5")]


# --- catalogue -----------------------------------------------------------


def test_http_fetch_returns_body(monkeypatch):
    response = MagicMock()
    response.__enter__.return_value.read.return_value = b"ok"
    monkeypatch.setattr(catalogue.urllib.request, "urlopen", lambda *a, **k: response)
    assert http_fetch("https://example.org") == b"ok"


@pytest.mark.parametrize(
    ("error", "logged"),
    [
        (urllib.error.HTTPError("u", 429, "slow", {}, io.BytesIO()), True),  # type: ignore[arg-type]
        (urllib.error.HTTPError("u", 404, "gone", {}, io.BytesIO()), False),  # type: ignore[arg-type]
        (urllib.error.URLError("no network"), True),
        (TimeoutError(), True),
    ],
)
def test_http_fetch_never_raises(monkeypatch, caplog, error, logged):
    def boom(*a, **k):
        raise error

    monkeypatch.setattr(catalogue.urllib.request, "urlopen", boom)
    with caplog.at_level(logging.WARNING):
        assert http_fetch("https://example.org") is None
    assert bool(caplog.records) is logged


def test_bad_json_is_no_match():
    assert OpenLibrary(lambda u: b"<html>").by_isbn("1") is None
    assert OpenLibrary(lambda u: b"[1]").by_isbn("1") is None


def test_lookup_switch_and_google_key(monkeypatch):
    monkeypatch.setenv("AUDIFY_METADATA_LOOKUP", "off")
    assert not lookup_enabled()
    monkeypatch.setenv("AUDIFY_METADATA_LOOKUP", "1")
    assert lookup_enabled()
    monkeypatch.delenv("GOOGLE_BOOKS_API_KEY", raising=False)
    assert [c.name for c in default_catalogues()] == ["openlibrary"]
    monkeypatch.setenv("GOOGLE_BOOKS_API_KEY", "k")
    assert [c.name for c in default_catalogues()] == ["openlibrary", "googlebooks"]


def test_google_title_search_drops_edition_facts():
    body = json.dumps(
        {
            "items": [
                {"volumeInfo": {"title": "Other", "authors": ["A"]}},
                {
                    "volumeInfo": {
                        "title": "T: a novel",
                        "authors": ["Ann A"],
                        "publisher": "P",
                        "categories": ["Fiction", "Ukraine -- Fiction"],
                        "description": "D",
                        "industryIdentifiers": [
                            {"type": "ISBN_13", "identifier": "978"}
                        ],
                    }
                },
            ]
        }
    ).encode()
    record = GoogleBooks("k", lambda u: body).by_title("T", ["A"])
    assert record is not None
    assert record.genres == ["Fiction"]
    assert record.description == "D"
    assert record.isbn == ""
    assert record.publisher == ""
    assert GoogleBooks("k", lambda u: b"{}").by_title("T", []) is None
    assert GoogleBooks("k", lambda u: b"{}").by_isbn("1") is None


def test_isbn_record_from_google_reads_isbn13():
    body = json.dumps(
        {
            "items": [
                {
                    "volumeInfo": {
                        "industryIdentifiers": [
                            {"type": "ISBN_10", "identifier": "10"},
                            {"type": "ISBN_13", "identifier": "13"},
                        ]
                    }
                }
            ]
        }
    ).encode()
    gb = GoogleBooks("k", lambda u: body)
    assert gb._record(json.loads(body)["items"][0]["volumeInfo"]).isbn == "13"


def test_open_library_without_work_or_author_names():
    edition = json.dumps(
        {"title": "T", "authors": [{"key": "/authors/X"}, "junk"], "works": []}
    ).encode()

    def fetch(url):
        return edition if "/isbn/" in url else b"{}"

    record = OpenLibrary(fetch).by_isbn("1")
    assert record is not None
    assert record.authors == []
    assert record.publisher == ""


def test_genre_cleanup_skips_non_strings_and_caps():
    subjects = [None, {"name": "Dict Genre"}, *[f"G{i}" for i in range(10)]]
    assert catalogue._clean_genres(subjects) == ["Dict Genre", "G0", "G1", "G2", "G3"]


def test_catalogue_exception_does_not_fail(caplog):
    broken = MagicMock()
    broken.name = "broken"
    broken.by_isbn.side_effect = RuntimeError("bug")
    meta = _meta(isbn="1")
    with caplog.at_level(logging.WARNING):
        assert enrich_from_catalogues(meta, [broken]) == []
    assert "broken lookup failed" in caplog.text


def test_no_title_no_isbn_and_complete_metadata():
    ol = MagicMock()
    ol.name = "ol"
    assert enrich_from_catalogues(BookMetadata(), [ol]) == []
    ol.by_isbn.assert_not_called()
    full = _meta(
        subtitle="s",
        genres=["g"],
        published_date="d",
        publisher="p",
        description="x",
        isbn="1",
    )
    assert enrich_from_catalogues(full, [ol]) == []
    ol.by_isbn.assert_not_called()


def test_fetch_cover_skips_records_without_url(tmp_path):
    assert fetch_cover([CatalogueRecord("x")], tmp_path / "c.jpg") is None


# --- AudiobookCreator wiring ----------------------------------------------


def _creator(tmp_path: Path, **overrides: Any) -> AudiobookCreator:
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return make_creator(
        tmp_path,
        source=tiny_epub(tmp_path, title="T", authors=["A"]),
        library_root=tmp_path / "lib",
        audiobook_path=work,
        book_metadata=_meta(),
        cover_image_path=None,
        m4b_outputs=[_file(work / "b.m4b")],
        **overrides,
    )


def test_publish_without_outputs_or_root(tmp_path, caplog):
    creator = _creator(tmp_path)
    creator.m4b_outputs = []
    with caplog.at_level(logging.ERROR):
        assert creator._publish_library_item() is None
    assert "nothing published" in caplog.text
    creator.library_root = None
    assert creator._publish_library_item() is None


def test_publish_refuses_a_foreign_folder(tmp_path, caplog):
    """A folder with no Item manifest is somebody else's, so it is left alone."""
    creator = _creator(tmp_path)
    (creator.library_root / "A" / "T").mkdir(parents=True)
    with caplog.at_level(logging.ERROR):
        assert creator._publish_library_item() is None
    assert "Not overwriting" in caplog.text


def test_publish_failure_is_logged_not_raised(tmp_path, caplog):
    creator = _creator(tmp_path)
    with (
        patch(
            "audify.audiobook_creator.apply_publish",
            side_effect=RuntimeError("disk full"),
        ),
        caplog.at_level(logging.ERROR),
    ):
        assert creator._publish_library_item() is None
    assert "disk full" in caplog.text


def test_book_key_for_pdf_and_on_failure(tmp_path):
    # A translated run translates its title through the LLM while it builds
    # the Book metadata; the key does not depend on that wording, so keep the
    # call off the network.
    with patch(
        "audify.audiobook_creator.translate_text",
        side_effect=lambda text, **_: text,
    ):
        creator = _creator(tmp_path, task="podcast", translate="pt")
    creator.reader = MagicMock(spec=PdfReader)
    creator.reader.cleaned_text = "some text"
    assert creator._book_key() is not None
    rendition = creator._rendition()
    assert rendition.kind == "podcast"
    assert rendition.translation_target == "pt"

    creator.reader = MagicMock()  # not a PDF, and the "EPUB" is not a zip
    creator.path = _file(tmp_path / "not-really.epub")
    assert creator._book_key() is None
    assert creator.book_key_error


def _unreadable_book(tmp_path: Path) -> AudiobookCreator:
    """A finished run whose Book key cannot be computed."""
    creator = _creator(tmp_path)
    creator.reader = MagicMock()  # not a PDF, and the "EPUB" is not a zip
    creator.path = _file(tmp_path / "not-really.epub")
    return creator


def _warnings(caplog: Any) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_without_a_book_key_a_republish_says_why_nothing_was_published(
    tmp_path, caplog
):
    """The Book key is what finds the book's own item, so the run cannot
    Re-publish; the folder in the way is not the whole story."""
    creator = _unreadable_book(tmp_path)
    (creator.library_root / "A" / "T").mkdir(parents=True)
    with caplog.at_level(logging.WARNING):
        assert creator._publish_library_item() is None
    assert len(_warnings(caplog)) == 1
    message = _warnings(caplog)[0]
    assert "Nothing was published" in message
    assert '"T"' in message
    assert "Book key" in message
    assert "already exists" in message
    assert not (creator.library_root / "A" / "T" / MANIFEST).exists()


def test_without_a_book_key_a_first_publish_warns_it_cannot_be_matched(
    tmp_path, caplog
):
    creator = _unreadable_book(tmp_path)
    with caplog.at_level(logging.WARNING):
        item = creator._publish_library_item()
    assert item == creator.library_root / "A" / "T"
    assert len(_warnings(caplog)) == 1
    assert "without a Book key" in _warnings(caplog)[0]
    assert read_manifest(item)["identity"] is None


def test_chapter_list_skips_empty_episodes_and_numbers_strays_by_position(tmp_path):
    """An empty Episode gets no chapter; an unnumbered one is titled by position.

    The chapter list and the embedded chapters come from the same tracks, so
    a stray episode_x.mp3, whose audio is in the book, is in both.
    """
    creator = _creator(tmp_path)
    episodes = tmp_path / "episodes"
    for name in ["episode_001.mp3", "episode_002.mp3", "episode_x.mp3"]:
        _file(episodes / name)
    creator.episodes_path = episodes
    creator.chapter_titles = []
    durations = {"episode_001.mp3": 5.0, "episode_002.mp3": 0.0, "episode_x.mp3": 3.0}
    with patch(
        "audify.audiobook_creator.AudioProcessor.get_duration",
        side_effect=lambda p: durations[Path(p).name],
    ):
        marks = creator._whole_book_chapters()
    assert [(m.title, m.start, m.end) for m in marks] == [
        ("Episode 1", 0.0, 5.0),
        ("Episode 3", 5.0, 8.0),
    ]
    creator.episodes_path = None  # type: ignore[assignment]
    assert creator._whole_book_chapters() == []
