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

from audify.library.adopt import OldOutput, plan_adoption
from audify.library.override import OVERRIDE_FILE
from audify.text_to_speech import EpubSynthesizer
from audify.utils.text import get_file_name_title
from tests.fixtures.books import Chapter, make_epub
from tests.fixtures.creators import make_creator

OVERRIDE = {"language": "pt-BR", "publisher": "Boitempo"}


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


def test_the_creator_titles_a_titleless_epub_from_the_readers_placeholder(tmp_path):
    """Current behaviour, and a defect: ``missing title`` reaches the library.

    ``EpubReader.get_title`` returns the string ``missing title`` when the OPF
    has none, and the creator takes the reader's title as its fallback.
    """
    source = _epub(tmp_path / "the_wandering_earth.epub", title=None)

    creator = make_creator(tmp_path, source=source, task="direct", translate=None)

    assert creator.book_metadata.title == "missing title"
    assert creator.book_metadata.provenance["title"] == "filename"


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
        scratch_dir=tmp_path / "scratch",
    )

    assert plan.metadata.title == "A Ordem do Capital"
    assert plan.metadata.publisher == "Boitempo"
    # A defect: adoption never normalises, so the region survives into the
    # library while every other caller writes "pt".
    assert plan.metadata.language == "pt-BR"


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
        scratch_dir=tmp_path / "scratch",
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
        narrators=["an older Audify"],
        scratch_dir=tmp_path / "scratch",
    )

    assert plan.metadata.narrators == ["an older Audify"]


def test_the_direct_path_resolves_the_ebook_only(tmp_path):
    """Current behaviour, and a defect: the override is not read at all.

    The direct path also names its work directory after the title, while the
    creator names it after the ebook's file name, so the override would have
    to be in two places.
    """
    source = _epub(tmp_path / "a_ordem_do_capital_mattei_2023.epub")
    out = tmp_path / "out"
    _write_override(out / get_file_name_title("A Ordem do Capital"))
    _write_override(out / get_file_name_title(source.stem))

    synthesizer = EpubSynthesizer(path=source, output_dir=out, confirm=False)

    metadata = synthesizer.book_metadata
    assert metadata.title == "A Ordem do Capital"
    assert metadata.authors == ["Alfred W. Crosby"]
    assert metadata.publisher == ""
    assert metadata.language == "en"
