"""Tests for PDF as Source ebook: metadata, Book key and publishing."""

import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

from reportlab.pdfgen import canvas

from audify.audiobook_creator import AudiobookCreator
from audify.library.identity import ItemIdentity
from audify.library.metadata import book_metadata_from_pdf, title_from_filename
from audify.library.override import OVERRIDE_FILE
from audify.library.publish import find_library_item, publish_item
from audify.text_to_speech import PdfSynthesizer
from tests.fixtures.audio import m4b_tags, wav_bytes
from tests.fixtures.capabilities import needs_ffmpeg
from tests.fixtures.creators import make_creator
from tests.fixtures.publishing import make_request


def _pdf(
    path: Path,
    text: str = "Chapter one. It was a dark night.",
    title: Optional[str] = None,
    author: Optional[str] = None,
    subject: Optional[str] = None,
    keywords: Optional[str] = None,
) -> Path:
    c = canvas.Canvas(str(path))
    if title is not None:
        c.setTitle(title)
    if author is not None:
        c.setAuthor(author)
    if subject is not None:
        c.setSubject(subject)
    if keywords is not None:
        c.setKeywords(keywords)
    c.drawString(72, 720, text)
    c.save()
    return path


def test_info_dictionary_becomes_book_metadata(tmp_path):
    path = _pdf(
        tmp_path / "x.pdf",
        title="MLOps with Databricks",
        author="Maria Vechtomova and Basak Eskili",
        subject="Production ML on Databricks.",
        keywords="mlops, databricks",
    )
    meta = book_metadata_from_pdf(path, narrators=["Kokoro (af_bella)"])
    assert meta.title == "MLOps with Databricks"
    assert meta.authors == ["Maria Vechtomova", "Basak Eskili"]
    assert meta.description == "Production ML on Databricks."
    assert meta.tags == ["mlops", "databricks"]
    assert meta.provenance["title"] == "ebook"
    assert meta.provenance["narrators"] == "audify"


def test_empty_info_dictionary_uses_the_file_name(tmp_path):
    path = _pdf(tmp_path / "the_wandering-earth.pdf", title="", author="")
    meta = book_metadata_from_pdf(path)
    assert meta.title == "The Wandering Earth"
    assert meta.provenance["title"] == "filename"
    assert meta.authors == []
    assert meta.isbn == ""


def test_word_processor_titles_are_ignored(tmp_path):
    for junk in ["Microsoft Word - draft7.docx", "thesis_final.pdf"]:
        meta = book_metadata_from_pdf(_pdf(tmp_path / "real_name.pdf", title=junk))
        assert meta.title == "Real Name"


def test_generator_placeholders_are_ignored(tmp_path):
    # reportlab's defaults when no title or author is set.
    meta = book_metadata_from_pdf(_pdf(tmp_path / "mlops_with_databricks.pdf"))
    assert meta.title == "Mlops With Databricks"
    assert meta.authors == []


def test_unreadable_pdf_still_gets_a_title(tmp_path):
    path = tmp_path / "broken_book.pdf"
    path.write_bytes(b"not a pdf")
    assert book_metadata_from_pdf(path).title == "Broken Book"


def test_title_from_filename_keeps_acronyms_and_mixed_case():
    assert title_from_filename(Path("intro_to_NLP.pdf")) == "Intro To NLP"
    assert title_from_filename(Path("iPhone_Guide.pdf")) == "iPhone Guide"


def _pypdf_file(path: Path, info: dict[str, Any]) -> Path:
    """A PDF whose info entries are written raw (null and indirect values
    included); add_metadata would turn them into text."""
    from pypdf import PdfWriter
    from pypdf.generic import NameObject, TextStringObject

    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    entries: Any = writer._info.get_object() if writer._info else None
    assert entries is not None
    for key, value in info.items():
        if isinstance(value, str):
            value = TextStringObject(value)
        entries[NameObject(key)] = value
    writer.write(path)
    return path


def test_null_info_values_are_absent(tmp_path):
    from pypdf.generic import NullObject

    path = _pypdf_file(
        tmp_path / "null_title.pdf", {"/Title": NullObject(), "/Author": NullObject()}
    )
    meta = book_metadata_from_pdf(path)
    assert meta.title == "Null Title"
    assert meta.authors == []


def test_indirect_title_is_resolved(tmp_path):
    from pypdf.generic import IndirectObject, TextStringObject

    def build(path: Path) -> Path:
        from pypdf import PdfWriter
        from pypdf.generic import NameObject

        writer = PdfWriter()
        writer.add_blank_page(100, 100)
        ref: IndirectObject = writer._add_object(TextStringObject("Indirect Title"))
        entries: Any = writer._info.get_object() if writer._info else None
        entries[NameObject("/Title")] = ref
        writer.write(path)
        return path

    path = build(tmp_path / "x.pdf")
    assert book_metadata_from_pdf(path).title == "Indirect Title"


def test_author_separator_is_case_insensitive(tmp_path):
    path = _pypdf_file(tmp_path / "x.pdf", {"/Author": "Jane Doe AND John Smith"})
    assert book_metadata_from_pdf(path).authors == ["Jane Doe", "John Smith"]


def _creator(tmp_path: Path, pdf: Path) -> AudiobookCreator:
    return make_creator(tmp_path, source=pdf, task="direct", translate=None)


class _WritingTTSConfig:
    """A speech provider that writes real WAV bytes for whatever it is asked.

    A real object rather than a mock: the synthesizer asks it six things
    about itself before it synthesizes anything, and a mock answers each of
    them with another mock.
    """

    provider_name = "kokoro"
    voice = "Zoey"
    max_text_length = 1000
    limit_unit = "characters"

    def is_available(self) -> bool:
        return True

    def get_available_voices(self) -> list[str]:
        return []

    def synthesize(self, text: str, output_path: Path) -> bool:
        Path(output_path).write_bytes(wav_bytes())
        return True


@needs_ffmpeg
def test_a_direct_pdf_run_tags_the_audio_it_writes(tmp_path):
    """A direct PDF run used to write an untagged file.

    PdfSynthesizer resolved no Book metadata at all, so the tag builder had
    nothing to write and the audio carried no title and no author. It now
    resolves the PDF's info dictionary and the Metadata override through the
    same resolver as the EPUB path, and embeds the result.
    """
    out = tmp_path / "out"
    out.mkdir()
    pdf = _pdf(
        out / "book.pdf",
        title="MLOps with Databricks",
        author="Maria Vechtomova",
    )
    (out / OVERRIDE_FILE).write_text(
        json.dumps({"authors": ["Ann Author"]}), encoding="utf-8"
    )

    synthesizer = PdfSynthesizer(
        pdf_path=pdf,
        output_dir=out,
        speaker="Zoey",
        model_name="phonon:40m-en",
        tts_provider="kokoro",
    )
    with patch(
        "audify.text_to_speech.get_tts_config", return_value=_WritingTTSConfig()
    ):
        result = synthesizer.synthesize()

    assert synthesizer.book_metadata.title == "MLOps with Databricks"
    assert synthesizer.book_metadata.provenance["authors"] == "override"
    tags = m4b_tags(result)
    assert tags["title"] == "MLOps with Databricks"
    assert tags["artist"] == "Ann Author"
    assert tags["composer"] == "Phonon (Zoey)"


def test_rerunning_the_same_pdf_finds_the_same_item(tmp_path):
    root = tmp_path / "lib"
    pdf = _pdf(tmp_path / "book.pdf", title="A Book", author="Ann Author")
    audio = tmp_path / "a.m4b"
    audio.write_bytes(b"audio")

    key = _creator(tmp_path, pdf)._book_key()
    assert key is not None
    identity = ItemIdentity(key, task="book")
    item = publish_item(
        make_request(
            root,
            book_metadata_from_pdf(pdf),
            [audio],
            source_ebook=pdf,
            book_key=identity.book_key,
        )
    )
    assert (item / "A Book.pdf").exists()

    # Same text, different metadata (a fixed-up title) -> same Book key.
    edited = _pdf(tmp_path / "edited.pdf", title="A Better Title", author="Ann Author")
    again = _creator(tmp_path, edited)._book_key()
    assert again == key
    assert find_library_item(root, ItemIdentity(again, task="book")) == item

    other = _pdf(tmp_path / "other.pdf", text="A different book entirely.")
    assert _creator(tmp_path, other)._book_key() != key
    assert find_library_item(root, ItemIdentity("v1:none", task="book")) is None
