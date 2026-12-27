"""Tests for Book metadata built from an EPUB and its M4B tag carrier."""

import subprocess
from pathlib import Path

import pytest
from ebooklib import epub

from audify.library.metadata import (
    BookMetadata,
    SeriesEntry,
    book_metadata_from_epub,
    narrator_label,
)
from audify.utils.m4b_builder import escape_ffmetadata, write_metadata_header

OPF = "http://www.idpf.org/2007/opf"


def _book(**fields) -> epub.EpubBook:
    book = epub.EpubBook()
    book.set_identifier(fields.get("identifier", "urn:uuid:1234"))
    if "title" in fields:
        book.set_title(fields["title"])
    if "language" in fields:
        book.set_language(fields["language"])
    for author in fields.get("authors", []):
        book.add_author(author)
    for name in ("date", "publisher", "description"):
        if name in fields:
            book.add_metadata("DC", name, fields[name])
    for subject in fields.get("subjects", []):
        book.add_metadata("DC", "subject", subject)
    if "isbn" in fields:
        book.add_metadata("DC", "identifier", fields["isbn"], {"id": "isbn"})
    if "series" in fields:
        book.add_metadata(
            None, "meta", "", {"name": "calibre:series", "content": fields["series"]}
        )
        book.add_metadata(
            None,
            "meta",
            "",
            {"name": "calibre:series_index", "content": fields["series_index"]},
        )
    return book


def _round_trip(book: epub.EpubBook, tmp_path: Path) -> epub.EpubBook:
    """Write and re-read, so the test exercises a parsed OPF as Audify sees it."""
    chapter = epub.EpubHtml(title="One", file_name="one.xhtml", lang="en")
    chapter.content = "<h1>One</h1><p>Text.</p>"
    book.add_item(chapter)
    book.toc = [chapter]
    book.spine = [chapter]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    path = tmp_path / "book.epub"
    epub.write_epub(str(path), book)
    return epub.read_epub(str(path))


def test_full_opf_maps_to_book_metadata(tmp_path):
    book = _round_trip(
        _book(
            title="A Ordem do Capital",
            language="pt",
            authors=["Clara E. Mattei"],
            date="2023-05-01",
            publisher="Boitempo",
            description="<p>Como economistas <b>inventaram</b> a austeridade.</p>",
            subjects=["Economics", "History"],
            isbn="urn:isbn:978-65-5717-123-4",
            series="Ensaios",
            series_index="2.0",
        ),
        tmp_path,
    )
    meta = book_metadata_from_epub(book, narrators=["Kokoro (af_bella)"])

    assert meta.title == "A Ordem do Capital"
    assert meta.authors == ["Clara E. Mattei"]
    assert meta.language == "pt"
    assert meta.published_year == "2023"
    assert meta.publisher == "Boitempo"
    assert meta.description == "Como economistas inventaram a austeridade."
    assert meta.genres == ["Economics", "History"]
    assert meta.isbn == "9786557171234"
    assert meta.series == [SeriesEntry("Ensaios", "2")]
    assert meta.narrators == ["Kokoro (af_bella)"]


def test_missing_fields_stay_empty(tmp_path):
    book = _round_trip(_book(title="Only a title", language="en"), tmp_path)
    meta = book_metadata_from_epub(book)

    assert meta.authors == []
    assert meta.isbn == ""
    assert meta.description == ""
    assert meta.series == []
    tags = meta.m4b_tags()
    assert set(tags) == {"title", "album"}
    assert "Unknown" not in " ".join(tags.values())


def test_uuid_identifier_is_not_an_isbn(tmp_path):
    book = _round_trip(_book(title="T", language="en"), tmp_path)
    assert book_metadata_from_epub(book).isbn == ""


def test_m4b_tags_use_standard_mp4_keys_only():
    meta = BookMetadata(
        title="T",
        authors=["A", "B"],
        narrators=["Kokoro (af_bella)"],
        published_date="1999-01-01",
        genres=["Fiction"],
        description="D",
        series=[SeriesEntry("S", "3")],
        language="pt",
        publisher="P",
        isbn="9780000000002",
    )
    tags = meta.m4b_tags(track=1, total_tracks=2)

    assert tags == {
        "title": "T",
        "album": "T",
        "artist": "A, B",
        "album_artist": "A, B",
        "composer": "Kokoro (af_bella)",
        "date": "1999",
        "genre": "Fiction",
        "comment": "D",
        "description": "D",
        "show": "S",
        "grouping": "S",
        "episode_id": "3",
        "track": "1/2",
    }


@pytest.mark.parametrize(
    ("engine", "voice", "expected"),
    [
        ("kokoro", "af_bella", "Kokoro (af_bella)"),
        ("openai", None, "Openai"),
        ("", "x", "TTS (x)"),
    ],
)
def test_narrator_label(engine, voice, expected):
    assert narrator_label(engine, voice) == expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("phonon:40m-en", "Phonon (Zoey)"),
        ("phonon", "Phonon (Zoey)"),
        ("kokoro", "Kokoro (Zoey)"),
        ("hf.co/someone/fancy-tts:q8", "Fancy-tts (Zoey)"),
        (None, "Kokoro (Zoey)"),
    ],
)
def test_narrator_names_the_speech_model_behind_a_kokoro_compatible_api(
    model, expected
):
    # "kokoro" is the provider (any Kokoro-compatible API); the model decides
    # who is actually speaking, e.g. Phonon through Ollama.
    assert narrator_label("kokoro", "Zoey", model=model) == expected


def test_model_does_not_rename_other_providers():
    assert narrator_label("openai", "nova", model="phonon") == "Openai (nova)"


def test_escape_ffmetadata():
    assert escape_ffmetadata("a=b;c#d\\e") == "a\\=b\\;c\\#d\\\\e"
    assert escape_ffmetadata("line1\nline2") == "line1\\\nline2"


def test_header_writes_tags_before_chapters(tmp_path):
    path = tmp_path / "chapters.txt"
    write_metadata_header(path, {"title": "X = Y", "artist": "", "genre": "G"})
    text = path.read_text()

    assert text.startswith(";FFMETADATA1\n")
    assert "title=X \\= Y\n" in text
    assert "artist=" not in text
    assert "genre=G\n" in text


@pytest.mark.skipif(
    subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
    reason="ffmpeg not installed",
)
def test_tags_survive_into_m4b(tmp_path):
    """End to end through FFmpeg: the tags land in the M4B and ffprobe reads them."""
    from audify.utils.m4b_builder import assemble_m4b

    raw = tmp_path / "in.tmp.m4b"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=22050:cl=mono",
            "-t",
            "1",
            "-c:a",
            "aac",
            "-f",
            "mp4",
            str(raw),
        ],
        check=True,
    )
    meta = BookMetadata(
        title="Título; com = sinais",
        authors=["Clara E. Mattei"],
        narrators=["Kokoro (pf_dora)"],
        published_date="2023",
        description="Linha 1\nLinha 2",
    )
    metadata_path = tmp_path / "chapters.txt"
    write_metadata_header(metadata_path, meta.m4b_tags())
    out = tmp_path / "out.m4b"
    assemble_m4b(raw, metadata_path, out)

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format_tags",
            "-of",
            "default=nw=1",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "TAG:title=Título; com = sinais" in probe
    assert "TAG:artist=Clara E. Mattei" in probe
    assert "TAG:composer=Kokoro (pf_dora)" in probe
    assert "TAG:date=2023" in probe


def test_creator_builds_tags_from_a_real_epub(tmp_path):
    """The audiobook creator turns the Source ebook's OPF into M4B tags."""
    from audify.audiobook_creator import AudiobookCreator
    from audify.readers.ebook import EpubReader

    book = _book(
        title="Everything Is Illuminated",
        language="en",
        authors=["Jonathan Safran Foer"],
        date="2002",
    )
    chapter = epub.EpubHtml(title="One", file_name="one.xhtml", lang="en")
    chapter.content = "<h1>One</h1><p>Text.</p>"
    book.add_item(chapter)
    book.toc = [chapter]
    book.spine = [chapter]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    path = tmp_path / "book.epub"
    epub.write_epub(str(path), book)

    creator = object.__new__(AudiobookCreator)
    creator.reader = EpubReader(path)
    creator.title = creator.reader.title
    creator.language = "en"
    creator.tts_provider = "kokoro"
    creator.speaker = "af_bella"
    creator.book_metadata = creator._build_book_metadata()

    tags = creator._book_tags(track=2, total_tracks=3)
    assert tags["title"] == "Everything Is Illuminated"
    assert tags["artist"] == "Jonathan Safran Foer"
    assert tags["composer"] == "Kokoro (af_bella)"
    assert tags["date"] == "2002"
    assert tags["track"] == "2/3"


def test_authors_drop_separators_and_non_author_roles():
    from audify.library.metadata import OPF_NS, _authors

    book = epub.EpubBook()
    book.add_author("Clara E. Mattei;", role="aut", uid="c1")
    book.add_author("A. Translator", role="trl", uid="c2")  # EPUB 3 refines
    book.add_author("Ann One; Bob Two", uid="c3")
    book.add_metadata("DC", "creator", "E. Ditor", {"{%s}role" % OPF_NS: "edt"})
    assert _authors(book) == ["Clara E. Mattei", "Ann One", "Bob Two"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # sort form plus a MARC relator code, as Calibre writes it
        ("Crosby, Alfred W. (frw)", ["Alfred W. Crosby"]),
        ("Crosby, Alfred W.", ["Alfred W. Crosby"]),
        ("McRaney, David", ["David McRaney"]),
        # a role word and two names in one creator
        (
            "organização Breno Altman, Maria Caramez Carlotto",
            ["Breno Altman", "Maria Caramez Carlotto"],
        ),
        ("edited by Ann One and Bob Two", ["Ann One", "Bob Two"]),
        ("Ann One & Bob Two", ["Ann One", "Bob Two"]),
        # left alone
        ("Martin Luther King, Jr.", ["Martin Luther King, Jr."]),
        ("Deng Xiaoping", ["Deng Xiaoping"]),
        ("Brett Christophers;", ["Brett Christophers"]),
    ],
)
def test_author_names_are_tidied(raw, expected):
    from audify.library.metadata import _authors

    book = epub.EpubBook()
    book.add_author(raw)
    assert _authors(book) == expected


def test_editors_stand_in_when_there_is_no_author():
    from audify.library.metadata import OPF_NS, _authors

    book = epub.EpubBook()
    book.add_metadata("DC", "creator", "E. Ditor", {"{%s}role" % OPF_NS: "edt"})
    book.add_author("A. Translator", role="trl", uid="t1")
    assert _authors(book) == ["E. Ditor"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("en", "en"),
        ("en-US", "en"),
        ("EN_gb", "en"),
        ("eng", "en"),
        ("pt-BR", "pt"),
        ("por", "pt"),
        ("fre", "fr"),
        ("ger", "de"),
        ("Portuguese", "pt"),
        ("", ""),
        ("tlh", "tlh"),  # unknown codes are kept, lowercased
    ],
)
def test_language_is_one_code_per_language(raw, expected):
    from audify.library.metadata import normalize_language

    assert normalize_language(raw) == expected


def test_epub_language_is_normalised(tmp_path):
    book = _round_trip(_book(title="T", language="en-US"), tmp_path)
    assert book_metadata_from_epub(book).language == "en"


def test_creator_narrator_names_phonon_behind_the_kokoro_api(tmp_path):
    from audify.audiobook_creator import AudiobookCreator
    from audify.readers.ebook import EpubReader

    book = _book(title="T", language="pt-BR", authors=["Crosby, Alfred W. (frw)"])
    path = tmp_path / "book.epub"
    chapter = epub.EpubHtml(title="One", file_name="one.xhtml", lang="pt")
    chapter.content = "<h1>Um</h1><p>Texto.</p>"
    book.add_item(chapter)
    book.toc = [chapter]
    book.spine = [chapter]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(path), book)

    creator = object.__new__(AudiobookCreator)
    creator.reader = EpubReader(path)
    creator.title = creator.reader.title
    creator.language = "pt"
    creator.tts_provider = "kokoro"
    creator.speaker = "Isadora"
    creator.model_name = "phonon:40m-pt"
    meta = creator._build_book_metadata()
    assert meta.narrators == ["Phonon (Isadora)"]
    assert meta.authors == ["Alfred W. Crosby"]
    assert meta.language == "pt"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # a name suffix in parentheses is not a relator code
        ("John Smith (III)", ["John Smith (III)"]),
        ("Ann One (trl)", ["Ann One"]),
        # sort forms with a compound surname, or a suffix
        ("García Márquez, Gabriel", ["Gabriel García Márquez"]),
        ("King, Martin Luther, Jr.", ["Martin Luther King, Jr."]),
        ("Smith, J. R.", ["J. R. Smith"]),
        # still a list of two people
        ("Ann One, Bob Two", ["Ann One", "Bob Two"]),
    ],
)
def test_sort_forms_and_suffixes_stay_one_author(raw, expected):
    from audify.library.metadata import _authors

    book = epub.EpubBook()
    book.add_author(raw)
    assert _authors(book) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Isaac Asimov, Arthur C. Clarke", ["Isaac Asimov", "Arthur C. Clarke"]),
        (
            "Douglas R. Hofstadter, Daniel C. Dennett",
            ["Douglas R. Hofstadter", "Daniel C. Dennett"],
        ),
        ("Pratchett, Terry & Gaiman, Neil", ["Terry Pratchett", "Neil Gaiman"]),
        ("Gaiman, Neil and Pratchett, Terry", ["Neil Gaiman", "Terry Pratchett"]),
        ("Smith, John R.", ["John R. Smith"]),
        ("Tolkien, J. R. R.", ["J. R. R. Tolkien"]),
        ("Van Gogh, Vincent", ["Vincent Van Gogh"]),
        (
            "Martin Luther King, Jr. and Coretta Scott King",
            ["Martin Luther King, Jr.", "Coretta Scott King"],
        ),
    ],
)
def test_multi_author_creators_split_before_sort_forms(raw, expected):
    from audify.library.metadata import _split_names

    assert _split_names(raw) == expected
