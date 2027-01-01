"""Book metadata resolution, as each of its callers produces it today.

Three callers resolve Book metadata: the LLM creator, the adoption of an old
output, and the direct TTS path. Each orders the same leaves (the Source
ebook, the Metadata override, the two enrichment rungs, the title and the
cover) on its own, so they disagree. These tests pin what each caller
resolves at the interface a user sees, so that moving the ordering into one
place can be shown to change nothing but the defects it names.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from ebooklib import epub

from audify.library.adopt import Adoption, OldOutput, plan_adoption
from audify.library.catalogue import CatalogueRecord
from audify.library.metadata import BookMetadata, narrator_label
from audify.library.override import OVERRIDE_FILE
from audify.library.resolve import (
    CATALOGUE_COVER,
    BookSource,
    Enrichment,
    resolve_book_metadata,
)
from audify.text_to_speech import EpubSynthesizer
from audify.utils.text import get_file_name_title
from tests.fixtures.books import Chapter, make_epub
from tests.fixtures.creators import make_creator

OVERRIDE = {"language": "pt-BR", "publisher": "Boitempo"}
JPEG = b"\xff\xd8\xff\xe0catalogue-cover"


def _epub(path: Path, title="A Ordem do Capital", **kwargs) -> Path:
    """An ebook with a regional language code and a sort-form author."""
    kwargs.setdefault("language", "en-US")
    kwargs.setdefault("authors", ["Crosby, Alfred W. (frw)"])
    return make_epub(
        path,
        identifier="x",
        title=title,
        chapters=[
            Chapter(
                title="One",
                content="<h1>One</h1><p>The ice came early.</p>",
                file_name="one.xhtml",
            )
        ],
        toc=None,
        **kwargs,
    )


def _write_override(work: Path, data=OVERRIDE) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    (work / OVERRIDE_FILE).write_text(json.dumps(data), encoding="utf-8")
    return work


class _Catalogue:
    """A catalogue that answers every query with one recorded record."""

    name = "openlibrary"

    def __init__(self, record=None, raises: bool = False) -> None:
        self.record = record
        self.raises = raises
        self.queries: list[tuple[str, str]] = []

    def _answer(self, kind: str, key: str):
        self.queries.append((kind, key))
        if self.raises:
            raise RuntimeError("the catalogue is down")
        return self.record

    def by_isbn(self, isbn):
        return self._answer("isbn", isbn)

    def by_title(self, title, authors):
        return self._answer("title", title)


# --- the resolution interface ---------------------------------------------


def test_the_same_book_resolves_alike_from_a_path_or_a_parsed_epub(tmp_path):
    """The two ebook-reading adapters must not drift apart again.

    The creator and the direct path hand over an already parsed EPUB,
    adoption hands over a path. Everything after that is the same book.
    """
    path = _epub(tmp_path / "a_ordem_do_capital.epub")
    work = _write_override(tmp_path / "work")

    from_path = resolve_book_metadata(BookSource(ebook=path, work_dir=work))
    from_parsed = resolve_book_metadata(
        BookSource(ebook=path, parsed_epub=epub.read_epub(str(path)), work_dir=work)
    )

    assert from_path.metadata == from_parsed.metadata
    assert from_path.metadata.provenance == from_parsed.metadata.provenance
    assert from_path.metadata.language == "pt"
    assert from_path.metadata.publisher == "Boitempo"


@pytest.mark.parametrize(
    ("name", "value", "provenance"),
    [
        ("title", "A Ordem do Capital", "ebook"),
        ("authors", ["Alfred W. Crosby"], "ebook"),
        ("description", "From the ebook.", "ebook"),
        ("language", "pt", "override"),
        ("publisher", "Boitempo", "override"),
        ("published_date", "2023", "openlibrary"),
        ("genres", ["History"], "openlibrary"),
        ("tags", ["winter"], "llm"),
        ("subtitle", "A Novel of the North", "llm"),
    ],
)
def test_precedence_is_override_then_ebook_then_catalogue_then_llm(
    tmp_path, name, value, provenance
):
    path = _epub(
        tmp_path / "a_ordem_do_capital.epub",
        description="From the ebook.",
        publisher="Ebook Press",
    )
    catalogue = _Catalogue(
        CatalogueRecord(
            "openlibrary",
            publisher="Catalogue Press",
            published_date="2023",
            genres=["History"],
            description="From the catalogue.",
        )
    )
    reply = json.dumps(
        {
            "description": "From the model.",
            "genres": ["Invented"],
            "tags": ["Winter"],
            "subtitle": "A Novel of the North",
        }
    )

    resolved = resolve_book_metadata(
        BookSource(
            ebook=path,
            work_dir=_write_override(tmp_path / "work"),
            text=lambda: "The ice came early.",
        ),
        Enrichment(catalogues=[catalogue], infer=lambda system, user: reply),
    )

    assert getattr(resolved.metadata, name) == value
    assert resolved.metadata.provenance[name] == provenance


def test_resolution_is_quiet_until_enrichment_is_asked_for(tmp_path):
    path = _epub(tmp_path / "a_ordem_do_capital.epub")
    catalogue = _Catalogue(CatalogueRecord("openlibrary", publisher="Catalogue Press"))

    quiet = resolve_book_metadata(BookSource(ebook=path))

    assert Enrichment.off() == Enrichment()
    assert quiet.metadata.publisher == ""
    assert quiet.records == ()
    assert catalogue.queries == []

    asked = resolve_book_metadata(
        BookSource(ebook=path), Enrichment(catalogues=[catalogue])
    )

    assert asked.metadata.publisher == "Catalogue Press"
    assert [kind for kind, _ in catalogue.queries] == ["title"]


def test_the_cover_is_the_callers_then_the_ebooks_then_a_catalogues(tmp_path):
    covered = _epub(tmp_path / "covered.epub", cover=b"\xff\xd8\xff\xe0epub-cover")
    bare = _epub(tmp_path / "bare.epub")
    offered = CatalogueRecord("openlibrary", cover_url="https://example/cover.jpg")
    own = tmp_path / "own.jpg"
    own.write_bytes(JPEG)

    callers = resolve_book_metadata(
        BookSource(ebook=covered, cover=own, cover_dir=tmp_path / "w1")
    )
    assert callers.cover == own
    assert "cover" not in callers.metadata.provenance

    ebooks = resolve_book_metadata(BookSource(ebook=covered, cover_dir=tmp_path / "w2"))
    assert ebooks.cover is not None
    assert ebooks.cover.read_bytes() == b"\xff\xd8\xff\xe0epub-cover"
    assert ebooks.metadata.provenance["cover"] == "ebook"

    catalogues = resolve_book_metadata(
        BookSource(ebook=bare, cover_dir=tmp_path / "w3"),
        Enrichment(catalogues=[_Catalogue(offered)], fetch=lambda url: JPEG),
    )
    assert catalogues.cover == tmp_path / "w3" / CATALOGUE_COVER
    assert catalogues.metadata.provenance["cover"] == "openlibrary"

    none = resolve_book_metadata(BookSource(ebook=bare, cover_dir=tmp_path / "w4"))
    assert none.cover is None
    assert "cover" not in none.metadata.provenance


def test_a_rung_that_fails_leaves_its_fields_empty(tmp_path):
    def angry(system: str, user: str) -> str:
        raise ConnectionError("no LLM endpoint")

    resolved = resolve_book_metadata(
        BookSource(
            ebook=_epub(tmp_path / "a_ordem_do_capital.epub"),
            text=lambda: "The ice came early.",
        ),
        Enrichment(catalogues=[_Catalogue(raises=True)], infer=angry),
    )

    assert resolved.metadata.title == "A Ordem do Capital"
    assert resolved.metadata.publisher == ""
    assert resolved.metadata.description == ""


def test_a_book_text_that_cannot_be_read_skips_the_llm(tmp_path):
    asked: list[str] = []

    def unreadable() -> str:
        raise RuntimeError("the spine is not readable")

    def generate(system: str, user: str) -> str:
        asked.append(user)
        return "{}"

    resolved = resolve_book_metadata(
        BookSource(ebook=_epub(tmp_path / "b.epub"), text=unreadable),
        Enrichment(infer=generate),
    )

    assert asked == []
    assert resolved.metadata.description == ""


@pytest.mark.parametrize("written", ["pt-BR", "por", "Portuguese"])
def test_an_override_language_becomes_one_iso_639_1_code(tmp_path, written):
    resolved = resolve_book_metadata(
        BookSource(
            ebook=_epub(tmp_path / "b.epub"),
            work_dir=_write_override(tmp_path / "work", {"language": written}),
        )
    )

    assert resolved.metadata.language == "pt"


def test_the_runs_own_language_is_normalised_too(tmp_path):
    resolved = resolve_book_metadata(
        BookSource(ebook=None, language="en-US", fallback_title="A Title")
    )

    assert resolved.metadata == BookMetadata(title="A Title", language="en")
    assert resolved.metadata.provenance == {"title": "filename", "language": "audify"}


def test_the_narrator_is_named_by_the_caller(tmp_path):
    resolved = resolve_book_metadata(
        BookSource(
            ebook=_epub(tmp_path / "b.epub"),
            narrators=[narrator_label("kokoro", "pf_dora", model="phonon:40m-pt")],
        )
    )

    assert resolved.metadata.narrators == ["Phonon (pf_dora)"]
    assert resolved.metadata.provenance["narrators"] == "audify"


# --- the callers -----------------------------------------------------------


def test_the_creator_resolves_the_ebook_the_override_and_the_narrator(tmp_path):
    source = _epub(tmp_path / "a_ordem_do_capital.epub")
    _write_override(tmp_path / "output" / "a_ordem_do_capital")

    creator = make_creator(
        tmp_path,
        source=source,
        voice="pf_dora",
        tts_provider="kokoro",
        task="direct",
        translate=None,
    )

    metadata = creator.book_metadata
    assert metadata.title == "A Ordem do Capital"
    assert metadata.authors == ["Alfred W. Crosby"]
    assert metadata.narrators == ["Kokoro (pf_dora)"]
    assert metadata.publisher == "Boitempo"
    # One ISO 639-1 code, even though the override wrote a region.
    assert metadata.language == "pt"
    assert metadata.provenance["title"] == "ebook"
    assert metadata.provenance["language"] == "override"
    assert metadata.provenance["publisher"] == "override"
    assert metadata.provenance["narrators"] == "audify"


def test_the_creator_enriches_only_when_it_publishes(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIFY_METADATA_LOOKUP", "1")
    catalogue = _Catalogue(CatalogueRecord("openlibrary", publisher="Catalogue Press"))

    with patch(
        "audify.audiobook_creator.default_catalogues", return_value=[catalogue]
    ) as factory:
        creator = make_creator(
            tmp_path,
            source=_epub(tmp_path / "a_ordem_do_capital.epub"),
            library_root=tmp_path / "lib",
            task="direct",
            translate=None,
        )

    assert creator.book_metadata.publisher == "Catalogue Press"
    assert creator.book_metadata.provenance["publisher"] == "openlibrary"
    assert factory.called

    unpublished = tmp_path / "unpublished"
    with patch("audify.audiobook_creator.default_catalogues") as factory:
        make_creator(
            unpublished,
            source=_epub(unpublished / "b.epub"),
            task="direct",
            translate=None,
        )

    factory.assert_not_called()


def test_a_run_that_asks_to_enrich_does_so_without_publishing(tmp_path, monkeypatch):
    """Spending catalogue calls is not the same decision as publishing.

    A run that keeps its audio in the work folder can still want the fields
    in its ``metadata.json``, for a publish later on.
    """
    monkeypatch.setenv("AUDIFY_METADATA_LOOKUP", "1")
    catalogue = _Catalogue(CatalogueRecord("openlibrary", publisher="Catalogue Press"))

    with patch(
        "audify.audiobook_creator.default_catalogues", return_value=[catalogue]
    ):
        creator = make_creator(
            tmp_path,
            source=_epub(tmp_path / "a_ordem_do_capital.epub"),
            enrich=True,
            task="direct",
            translate=None,
        )

    assert creator.library_root is None
    assert creator.book_metadata.publisher == "Catalogue Press"
    assert creator.book_metadata.provenance["publisher"] == "openlibrary"


def test_a_publishing_run_that_refuses_enrichment_asks_no_catalogue(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AUDIFY_METADATA_LOOKUP", "1")

    with patch("audify.audiobook_creator.default_catalogues") as factory:
        creator = make_creator(
            tmp_path,
            source=_epub(tmp_path / "a_ordem_do_capital.epub"),
            library_root=tmp_path / "lib",
            enrich=False,
            task="direct",
            translate=None,
        )

    factory.assert_not_called()
    assert creator.book_metadata.publisher == ""


def test_the_kill_switch_beats_a_run_that_asked_to_enrich(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIFY_METADATA_LOOKUP", "0")

    with patch("audify.audiobook_creator.default_catalogues") as factory:
        make_creator(
            tmp_path,
            source=_epub(tmp_path / "a_ordem_do_capital.epub"),
            enrich=True,
            task="direct",
            translate=None,
        )

    factory.assert_not_called()


def test_a_titleless_epub_is_titled_from_its_file_name(tmp_path):
    """An OPF with no title leaves the reader with none to report, and the
    file name is what the library gets instead."""
    source = _epub(tmp_path / "the_wandering_earth.epub", title=None)

    creator = make_creator(tmp_path, source=source, task="direct", translate=None)

    assert creator.book_metadata.title == "The Wandering Earth"
    assert creator.book_metadata.provenance["title"] == "filename"


def test_an_override_that_clears_the_title_keeps_it_cleared(tmp_path):
    """Clearing a wrong title is how a person says the book has none.

    The file-name fallback used to refill it, so a deliberate clear looked
    ignored. Publish names such an item after its Source ebook instead.
    """
    source = _epub(tmp_path / "the_wandering_earth.epub")
    work = _write_override(tmp_path / "work", {"title": None})

    resolved = resolve_book_metadata(BookSource(ebook=source, work_dir=work))

    assert resolved.metadata.title == ""
    assert resolved.metadata.provenance["title"] == "override"


def _old_output(tmp_path: Path, work_name: str = "a_ordem_do_capital") -> OldOutput:
    work = tmp_path / "output" / work_name
    work.mkdir(parents=True, exist_ok=True)
    m4b = work / f"{work_name}.m4b"
    m4b.write_bytes(b"not really an m4b")
    return OldOutput(name=work_name, audio=[m4b], work_dir=work)


def test_adoption_resolves_the_ebook_and_the_override(tmp_path):
    source = _epub(tmp_path / "books" / "a_ordem_do_capital.epub")
    output = _old_output(tmp_path)
    _write_override(output.work_dir)

    plan = plan_adoption(
        tmp_path / "library",
        output,
        {"a_ordem_do_capital": [source]},
        Adoption(scratch_dir=tmp_path / "scratch"),
    )

    assert plan.metadata.title == "A Ordem do Capital"
    assert plan.metadata.publisher == "Boitempo"
    # One ISO 639-1 code, like every other caller: the override wrote pt-BR.
    assert plan.metadata.language == "pt"


def test_adoption_takes_the_cover_from_the_ebook(tmp_path):
    source = _epub(
        tmp_path / "books" / "a_ordem_do_capital.epub",
        cover=b"\xff\xd8\xff\xe0epub-cover",
    )
    output = _old_output(tmp_path)

    plan = plan_adoption(
        tmp_path / "library",
        output,
        {"a_ordem_do_capital": [source]},
        Adoption(scratch_dir=tmp_path / "scratch"),
    )

    assert plan.cover is not None
    assert plan.cover.read_bytes() == b"\xff\xd8\xff\xe0epub-cover"
    assert plan.metadata.provenance["cover"] == "ebook"


def test_adoption_keeps_a_free_text_narrator(tmp_path):
    source = _epub(tmp_path / "books" / "a_ordem_do_capital.epub")
    output = _old_output(tmp_path)

    plan = plan_adoption(
        tmp_path / "library",
        output,
        {"a_ordem_do_capital": [source]},
        Adoption(
            narrators=["an older Audify"], scratch_dir=tmp_path / "scratch"
        ),
    )

    assert plan.metadata.narrators == ["an older Audify"]


def test_adoption_infers_from_the_text_only_when_asked(tmp_path):
    """Adopt has no LLM client of its own and makes no LLM call by default.

    ``publish --adopt --infer`` hands it one, and rung 2 then fills the
    fields the book's own text supports, as a run does.
    """
    source = _epub(tmp_path / "books" / "a_ordem_do_capital.epub")
    output = _old_output(tmp_path)
    reply = json.dumps(
        {
            "description": "A history of austerity.",
            "genres": ["History"],
            "tags": ["economics"],
            "subtitle": "",
        }
    )
    calls: list[str] = []

    def generate(system_prompt: str, user_prompt: str) -> str:
        calls.append(user_prompt)
        return reply

    offline = plan_adoption(
        tmp_path / "library",
        output,
        {"a_ordem_do_capital": [source]},
        Adoption(scratch_dir=tmp_path / "scratch"),
    )

    assert offline.metadata.description == ""
    assert calls == []

    inferred = plan_adoption(
        tmp_path / "library",
        output,
        {"a_ordem_do_capital": [source]},
        Adoption(infer=generate, scratch_dir=tmp_path / "scratch"),
    )

    assert inferred.metadata.description == "A history of austerity."
    assert inferred.metadata.genres == ["History"]
    assert inferred.metadata.provenance["description"] == "llm"
    # The prompt carries the book's own text, read off the matched ebook.
    assert "The ice came early." in calls[0]


def test_the_direct_path_reads_the_override_in_its_work_directory(tmp_path):
    """The direct path used to ignore the override entirely.

    Both entry points name the work directory after the book's title, so the
    same ``metadata.override.json`` is the one either command reads.
    """
    source = _epub(tmp_path / "a_ordem_do_capital_mattei_2023.epub")
    out = tmp_path / "out"
    _write_override(out / get_file_name_title("A Ordem do Capital"))

    synthesizer = EpubSynthesizer(path=source, output_dir=out, confirm=False)

    metadata = synthesizer.book_metadata
    assert metadata.title == "A Ordem do Capital"
    assert metadata.authors == ["Alfred W. Crosby"]
    assert metadata.publisher == "Boitempo"
    assert metadata.provenance["publisher"] == "override"
    # The override wrote pt-BR; the library holds one code per language.
    assert metadata.language == "pt"


def test_both_entry_points_read_one_override_in_one_work_directory(tmp_path):
    """The creator used to name its work directory after the ebook's file.

    An override written for one of the two commands then did nothing for the
    other, while the README documents one file in the book's work folder.
    """
    source = _epub(tmp_path / "a_ordem_do_capital_mattei_2023.epub")
    out = tmp_path / "out"
    _write_override(out / get_file_name_title("A Ordem do Capital"))

    creator = make_creator(tmp_path, source=source, work_dir=out)
    synthesizer = EpubSynthesizer(path=source, output_dir=out, confirm=False)

    assert creator.audiobook_path == synthesizer.audiobook_path
    assert creator.book_metadata.publisher == "Boitempo"
    assert creator.book_metadata.provenance["publisher"] == "override"


@pytest.mark.parametrize(
    ("translate_to", "prompted_in"),
    [("pt", "in Portuguese"), ("en", "in English"), (None, "in English")],
)
def test_rung_2_writes_in_the_language_of_the_rendition(
    tmp_path, translate_to, prompted_in
):
    """A Translated rendition's blurb is in its target language, not the book's.

    Translating an English book into English is no translation, so its
    fields stay in English, as they do without --translate.
    """
    systems: list[str] = []

    def generate(system: str, user: str) -> str:
        systems.append(system)
        return "{}"

    resolve_book_metadata(
        BookSource(ebook=_epub(tmp_path / "b.epub"), text=lambda: "Some text."),
        Enrichment(infer=generate, translate_to=translate_to),
    )

    assert len(systems) == 1
    assert prompted_in in systems[0]
