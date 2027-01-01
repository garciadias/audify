"""Tests for adopting outputs made before Library items existed."""

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from audify.cli import cli
from audify.library.adopt import (
    Adoption,
    adopt,
    find_old_outputs,
    index_ebooks,
    match_ebook,
)
from audify.library.publish import MANIFEST
from audify.utils.constants import ollama_api_base_url_default
from audify.utils.text import get_file_name_title
from tests.fixtures.audio import make_m4b
from tests.fixtures.books import Chapter, make_epub
from tests.fixtures.capabilities import needs_ffmpeg


def _epub(
    path: Path,
    title: str,
    author: str,
    text: str = "Chapter text.",
    cover: bool = False,
) -> Path:
    return make_epub(
        path,
        identifier=title,
        title=title,
        language="en",
        authors=[author],
        cover=b"\xff\xd8\xff\xe0epub-cover" if cover else None,
        chapters=[
            Chapter(
                title="One", content=f"<h1>One</h1><p>{text}</p>", file_name="one.xhtml"
            )
        ],
        toc=None,
    )


@pytest.fixture
def old_library(tmp_path):
    out = tmp_path / "output"
    books = tmp_path / "books"
    _epub(books / "Book One.epub", "Book One", "Ann Author")
    _epub(books / "Covered.epub", "Covered", "Cy Cover", "covered text", cover=True)
    make_m4b(out / "Covered.m4b", [("Only", 2)])
    work = out / "book_one"
    make_m4b(work / "book_one.m4b", [("Opening", 2), ("Ending", 2)])
    (work / "cover.jpg").write_bytes(b"\xff\xd8\xffcover")
    (work / "scripts").mkdir()
    (work / "scripts" / "episode_001.txt").write_text("script")
    make_m4b(out / "Loose Talk.m4b", [("Only", 2)])
    make_m4b(out / "long_book_part1" / "long_book_part1.m4b", [("A", 2)])
    make_m4b(out / "long_book_part2" / "long_book_part2.m4b", [("B", 2)])
    return out, books, tmp_path / "library"


def _tags(m4b: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_chapters",
            str(m4b),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def test_find_old_outputs_groups_parts_and_loose_files(tmp_path):
    out = tmp_path / "out"
    for rel in [
        "a/a.m4b",
        "b_part1/b_part1.m4b",
        "b_part2/b_part2.m4b",
        "Loose.m4b",
        "d_chapters_4-16/d.m4b",
        "e_chapters_3_5_9-11/e.m4b",
        "c/c.tmp.m4b",
        ".hidden/h.m4b",
    ]:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(b"x")
    (out / "done").mkdir()
    (out / "done" / "done.m4b").write_bytes(b"x")
    (out / "done" / MANIFEST).write_text("{}")
    found = {o.name: [p.name for p in o.audio] for o in find_old_outputs(out)}
    assert found == {
        "a": ["a.m4b"],
        "b": ["b_part1.m4b", "b_part2.m4b"],
        "loose": ["Loose.m4b"],
        # a --chapters run is its own output; matching strips the suffix
        "d_chapters_4-16": ["d.m4b"],
        "e_chapters_3_5_9-11": ["e.m4b"],
    }


def test_loose_parts_share_one_long_work_name(tmp_path):
    name = "三" * 40  # 120 bytes before adding the part number
    parts = [tmp_path / f"{name}_part{n}.m4b" for n in (1, 2)]
    for path in parts:
        path.touch()

    [output] = find_old_outputs(tmp_path)
    assert output.name == name
    assert output.audio == parts


def test_ebook_matching(tmp_path):
    _epub(tmp_path / "x" / "Book One.epub", "Book One", "A", "same")
    _epub(tmp_path / "y" / "Book One.epub", "Book One (fixed)", "A", "same")
    _epub(tmp_path / "x" / "Twin.epub", "Twin", "A", "first")
    _epub(tmp_path / "y" / "Twin.epub", "Twin", "A", "second")
    index = index_ebooks([tmp_path / "x", tmp_path / "y", tmp_path / "missing"])
    ebook, note = match_ebook("book_one", index)
    assert ebook is not None
    assert note == ""  # two copies, one Book key: fine
    assert match_ebook("twin", index)[1].startswith("unmatched (ambiguous")
    assert match_ebook("nothing", index) == (None, "unmatched")


@needs_ffmpeg
@pytest.mark.parametrize("parts", [0, 2])
def test_a_loose_m4b_of_a_long_mixed_title_finds_its_ebook(tmp_path, parts):
    """The M4B is named with the work name the creator gave the book."""
    books = tmp_path / "books"
    out = tmp_path / "out"
    stem = "Die weiße Rose " + "a" * 110 + " 三体"
    _epub(books / f"{stem}.epub", "Die weiße Rose", "Author", text="rose")
    work_name = get_file_name_title(stem)
    names = [f"{work_name}_part{n}" for n in range(1, parts + 1)] or [work_name]
    out.mkdir()
    for name in names:
        make_m4b(out / f"{name}.m4b", [("One", 1)])

    plans = adopt(out, tmp_path / "lib", [books], apply=False, echo=lambda _: None)
    assert [(p.output.name, p.ebook) for p in plans] == [
        (work_name, books / f"{stem}.epub")
    ]


@needs_ffmpeg
def test_adopt_pairs_each_cjk_output_with_its_own_ebook(tmp_path):
    books = tmp_path / "books"
    out = tmp_path / "out"
    titles = ["三体", "東京物語"]
    for title in titles:
        _epub(books / f"{title}.epub", title, "Author", text=title)
        (out / title).mkdir(parents=True)
        make_m4b(out / title / f"{title}.m4b", [("One", 1)])

    plans = adopt(out, tmp_path / "lib", [books], apply=False, echo=lambda _: None)
    assert {p.output.name: p.ebook for p in plans} == {
        title: books / f"{title}.epub" for title in titles
    }


@needs_ffmpeg
def test_dry_run_lists_the_plan_and_changes_nothing(old_library):
    out, books, lib = old_library
    before = sorted(p for p in out.rglob("*"))
    lines: list[str] = []
    plans = adopt(out, lib, [books], echo=lines.append)
    text = "\n".join(lines)

    assert sorted(p for p in out.rglob("*")) == before
    assert not lib.exists()
    assert len(plans) == 4
    assert "Book One.epub" in text
    assert "target: Ann Author/Book One/" in text
    assert "unmatched" in text
    assert "Long Book - Part 01.m4b" in text
    assert "Dry run" in text


@needs_ffmpeg
def test_apply_publishes_items_and_keeps_work_files(old_library):
    out, books, lib = old_library
    adopt(
        out,
        lib,
        [books],
        apply=True,
        adoption=Adoption(narrators=["Kokoro (af_bella)"]),
        echo=lambda s: None,
    )

    item = lib / "Ann Author" / "Book One"
    assert sorted(p.name for p in item.iterdir()) == [
        ".audify.json",
        "Book One.epub",
        "Book One.m4b",
        "cover.jpg",
        "metadata.json",
    ]
    probe = _tags(item / "Book One.m4b")
    assert probe["format"]["tags"]["title"] == "Book One"
    assert probe["format"]["tags"]["artist"] == "Ann Author"
    assert [c["tags"]["title"] for c in probe["chapters"]] == ["Opening", "Ending"]
    data = json.loads((item / "metadata.json").read_text())
    assert data["narrators"] == ["Kokoro (af_bella)"]
    assert [c["title"] for c in data["chapters"]] == ["Opening", "Ending"]

    # The old M4B and cover are gone; the work folder and scripts remain.
    assert not (out / "book_one" / "book_one.m4b").exists()
    assert not (out / "book_one" / "cover.jpg").exists()
    assert (out / "book_one" / "scripts" / "episode_001.txt").exists()

    # Unmatched: published without an ebook, titled from the file name.
    loose = lib / "Unknown Author" / "Loose Talk"
    assert not list(loose.glob("*.epub"))
    assert (loose / "Loose Talk.m4b").exists()

    # A loose M4B with no work folder takes its EPUB's cover.
    covered = lib / "Cy Cover" / "Covered"
    assert (covered / "cover.jpg").read_bytes() == b"\xff\xd8\xff\xe0epub-cover"
    assert (
        json.loads((covered / MANIFEST).read_text())["provenance"]["cover"] == "ebook"
    )

    # Parts: one item, track n/N, one continuous chapter list.
    long = lib / "Unknown Author" / "Long Book"
    assert _tags(long / "Long Book - Part 02.m4b")["format"]["tags"]["track"] == "2/2"
    chapters = json.loads((long / "metadata.json").read_text())["chapters"]
    assert [c["title"] for c in chapters] == ["A", "B"]
    assert chapters[1]["start"] == pytest.approx(chapters[0]["end"], abs=0.1)
    assert not list(lib.rglob(".*.adopt.m4b"))
    assert not list(out.rglob(".*.adopt.m4b"))


@needs_ffmpeg
def test_adopting_again_is_idempotent(old_library):
    out, books, lib = old_library
    adopt(out, lib, [books], apply=True, echo=lambda s: None)
    snapshot = {p: p.read_bytes() for p in lib.rglob("*") if p.is_file()}
    lines: list[str] = []
    plans = adopt(out, lib, [books], apply=True, echo=lines.append)
    assert plans == []
    assert {p: p.read_bytes() for p in lib.rglob("*") if p.is_file()} == snapshot


@needs_ffmpeg
def test_cli_publish_adopt(old_library):
    out, books, lib = old_library
    result = CliRunner().invoke(
        cli,
        [
            "publish",
            "--adopt",
            "--output",
            str(out),
            "--library-root",
            str(lib),
            "--ebooks",
            str(books),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Dry run" in result.output
    assert not lib.exists()


def test_cli_refuses_overlapping_folders(tmp_path):
    result = CliRunner().invoke(
        cli,
        [
            "publish",
            "--adopt",
            "--output",
            str(tmp_path),
            "--library-root",
            str(tmp_path / "lib"),
        ],
    )
    assert result.exit_code != 0


def _adopt_cli(tmp_path: Path, *extra: str):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return CliRunner().invoke(
        cli,
        [
            "publish",
            "--adopt",
            "--output",
            str(out),
            "--library-root",
            str(tmp_path / "lib"),
            *extra,
        ],
    )


def test_cli_reports_a_narrator_of_another_shape_and_adopts_it(tmp_path):
    """A typo in --narrator silently became library data.

    It is still accepted: a book made by an older Audify may name a voice no
    current setting can produce, so the label is reported, not refused.
    """
    reported = _adopt_cli(tmp_path, "--narrator", "kokoro af_bella")

    assert reported.exit_code == 0, reported.output
    assert "does not read as" in reported.output

    accepted = _adopt_cli(tmp_path, "--narrator", "Kokoro (af_bella)")

    assert accepted.exit_code == 0, accepted.output
    assert "does not read as" not in accepted.output


def test_cli_builds_an_llm_client_only_for_infer(tmp_path):
    """Adopt is offline by default: it had no LLM client anywhere in its
    call path, and ``--infer`` is the only thing that gives it one."""
    with patch("audify.audiobook_creator.LLMClient") as client:
        quiet = _adopt_cli(tmp_path)

        assert quiet.exit_code == 0, quiet.output
        assert client.call_count == 0

        asked = _adopt_cli(tmp_path, "--infer", "--llm-model", "api:deepseek/chat")

    assert asked.exit_code == 0, asked.output
    assert "Inferring metadata with api:deepseek/chat" in asked.output
    client.assert_called_once_with(
        ollama_api_base_url_default(), "api:deepseek/chat"
    )


def test_cli_hands_every_adoption_choice_to_adopt(tmp_path):
    """--narrator, --infer and --replace-item all reach the one Adoption."""
    with (
        patch("audify.audiobook_creator.LLMClient"),
        patch("audify.audiobook_creator.metadata_generator") as generator,
        patch("audify.library.adopt.adopt") as run_adopt,
    ):
        result = _adopt_cli(
            tmp_path,
            "--narrator",
            "Kokoro (af_bella)",
            "--infer",
            "--replace-item",
        )

    assert result.exit_code == 0, result.output
    adoption = run_adopt.call_args.kwargs["adoption"]
    assert list(adoption.narrators) == ["Kokoro (af_bella)"]
    assert adoption.infer is generator.return_value
    assert adoption.replace_item is True


def test_selection_and_full_run_are_not_parts_of_one_book(tmp_path):
    out = tmp_path / "out"
    for rel in ["f/f.m4b", "f_chapters_2-5/f.m4b"]:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(b"x")
    found = {o.name: [p.name for p in o.audio] for o in find_old_outputs(out)}
    assert found == {"f": ["f.m4b"], "f_chapters_2-5": ["f.m4b"]}


def test_an_output_without_an_ebook_is_still_a_book_rendition(tmp_path):
    """Its identity names the rendition kind, not the task that made it."""
    from audify.library.adopt import plan_adoption

    out = tmp_path / "out"
    (out / "loose").mkdir(parents=True)
    (out / "loose" / "loose.m4b").write_bytes(b"audio")
    plan = plan_adoption(tmp_path / "lib", find_old_outputs(out)[0], {})
    assert plan.ebook is None
    assert plan.identity.book_key.startswith("audio:")
    assert plan.identity.task == "book"


def test_selection_suffix_is_stripped_only_to_find_the_ebook(tmp_path):
    from audify.library.adopt import match_output_ebook

    _epub(tmp_path / "e" / "Book Chapters 3.epub", "Book Chapters 3", "A")
    _epub(tmp_path / "e" / "Novel.epub", "Novel", "A")
    index = index_ebooks([tmp_path / "e"])
    # an ebook whose own name ends like a selection keeps matching
    assert match_output_ebook("book_chapters_3", index)[0].name == (
        "Book Chapters 3.epub"
    )
    # a selection run of Novel finds Novel
    assert match_output_ebook("novel_chapters_2-4", index)[0].name == "Novel.epub"
    assert match_output_ebook("other_chapters_2", index) == (None, "unmatched")


@needs_ffmpeg
def test_two_runs_of_one_book_are_not_both_adopted(tmp_path):
    books = tmp_path / "books"
    _epub(books / "Novel.epub", "Novel", "Ann Author")
    out = tmp_path / "out"
    make_m4b(out / "novel" / "novel.m4b", [("One", 1)])
    make_m4b(out / "novel_chapters_1" / "novel.m4b", [("One", 1)])
    lines: list[str] = []
    plans = adopt(out, tmp_path / "lib", [books], apply=False, echo=lines.append)
    assert len(plans) == 1
    assert any(line.startswith("SKIP novel_chapters_1") for line in lines)


@needs_ffmpeg
def test_plan_lists_the_ebook_name_a_republish_keeps(tmp_path):
    books = tmp_path / "books"
    _epub(books / "Novel.epub", "Novel", "Ann Author")
    out = tmp_path / "out"
    lib = tmp_path / "lib"
    make_m4b(out / "novel" / "novel.m4b", [("One", 1)])
    adopt(out, lib, [books], apply=True, echo=lambda s: None)
    item = lib / "Ann Author" / "Novel"
    # an item published before ebooks were renamed
    (item / "Novel.epub").rename(item / "novel-download.epub")
    manifest = json.loads((item / MANIFEST).read_text())
    manifest["ebook"] = "novel-download.epub"
    manifest["files"]["novel-download.epub"] = manifest["files"].pop("Novel.epub")
    (item / MANIFEST).write_text(json.dumps(manifest))

    make_m4b(out / "novel" / "novel.m4b", [("One", 2)])
    plans = adopt(out, lib, [books], apply=False, echo=lambda s: None)
    assert "novel-download.epub" in plans[0].files
    assert "Novel.epub" not in plans[0].files


@needs_ffmpeg
def test_a_dry_run_lists_the_file_an_adoption_removes(tmp_path):
    """The item's old audio goes when the book is adopted under a new title."""
    books = tmp_path / "books"
    _epub(books / "Novel.epub", "Novel", "Ann Author")
    out = tmp_path / "out"
    lib = tmp_path / "lib"
    make_m4b(out / "novel" / "novel.m4b", [("One", 1)])
    adopt(out, lib, [books], apply=True, echo=lambda s: None)
    item = lib / "Ann Author" / "Novel"
    assert (item / "Novel.m4b").exists()

    # The same book again, this time as two Parts: the single old file goes.
    make_m4b(out / "novel" / "novel_part1.m4b", [("One", 2)])
    make_m4b(out / "novel" / "novel_part2.m4b", [("Two", 2)])
    printed: list[str] = []
    plans = adopt(out, lib, [books], apply=False, echo=printed.append)
    assert list(plans[0].publish.deletes) == ["Novel.m4b"]
    assert "    delete: Novel.m4b" in "\n".join(printed)
    assert (item / "Novel.m4b").exists()  # a dry run changes nothing


@needs_ffmpeg
def test_a_selection_never_replaces_an_adopted_book(tmp_path):
    """Second adopt run: the --chapters folder skipped the first time must
    not re-publish over the full book."""
    books = tmp_path / "books"
    _epub(books / "Novel.epub", "Novel", "Ann Author")
    out = tmp_path / "out"
    lib = tmp_path / "lib"
    make_m4b(out / "novel" / "novel.m4b", [("One", 1), ("Two", 1), ("Three", 1)])
    make_m4b(out / "novel_chapters_2" / "novel.m4b", [("Two", 1)])
    adopt(out, lib, [books], apply=True, echo=lambda s: None)
    item_m4b = lib / "Ann Author" / "Novel" / "Novel.m4b"
    full = item_m4b.read_bytes()

    lines: list[str] = []
    adopt(out, lib, [books], apply=True, echo=lines.append)
    assert item_m4b.read_bytes() == full
    assert any(line.startswith("SKIP novel_chapters_2") for line in lines)
    # the selection's own M4B is kept, since it was not adopted
    assert (out / "novel_chapters_2" / "novel.m4b").exists()


@needs_ffmpeg
def test_a_selection_is_adopted_when_the_book_has_no_item(tmp_path):
    books = tmp_path / "books"
    _epub(books / "Novel.epub", "Novel", "Ann Author")
    out = tmp_path / "out"
    make_m4b(out / "novel_chapters_2" / "novel.m4b", [("Two", 1)])
    plans = adopt(out, tmp_path / "lib", [books], apply=True, echo=lambda s: None)
    assert len(plans) == 1
    assert (tmp_path / "lib" / "Ann Author" / "Novel" / "Novel.m4b").exists()


@needs_ffmpeg
def test_adopting_a_selection_records_it(tmp_path):
    books = tmp_path / "books"
    _epub(books / "Novel.epub", "Novel", "Ann Author")
    out = tmp_path / "out"
    make_m4b(out / "novel_chapters_2-4_7" / "novel.m4b", [("Two", 1)])
    adopt(out, tmp_path / "lib", [books], apply=True, echo=lambda s: None)
    item = tmp_path / "lib" / "Ann Author" / "Novel"
    assert json.loads((item / MANIFEST).read_text())["selection"] == "2-4,7"


@needs_ffmpeg
def test_a_full_run_is_not_adopted_over_a_selection_item(tmp_path):
    books = tmp_path / "books"
    _epub(books / "Novel.epub", "Novel", "Ann Author")
    out = tmp_path / "out"
    lib = tmp_path / "lib"
    make_m4b(out / "novel_chapters_2" / "novel.m4b", [("Two", 1)])
    adopt(out, lib, [books], apply=True, echo=lambda s: None)
    item_m4b = lib / "Ann Author" / "Novel" / "Novel.m4b"
    before = item_m4b.read_bytes()

    make_m4b(out / "novel" / "novel.m4b", [("One", 1), ("Two", 1)])
    lines: list[str] = []
    plans = adopt(out, lib, [books], apply=True, echo=lines.append)
    assert plans == []
    assert any(line.startswith("SKIP novel:") for line in lines)
    assert item_m4b.read_bytes() == before
    assert (out / "novel" / "novel.m4b").exists()


@needs_ffmpeg
def test_replace_item_adopts_a_selection_over_the_full_book(tmp_path):
    """The same rule as convert --replace-item, and the same cost: the
    adopted selection overwrites the item the full book holds."""
    books = tmp_path / "books"
    _epub(books / "Novel.epub", "Novel", "Ann Author")
    out = tmp_path / "out"
    lib = tmp_path / "lib"
    make_m4b(out / "novel" / "novel.m4b", [("One", 1), ("Two", 1), ("Three", 1)])
    adopt(out, lib, [books], apply=True, echo=lambda s: None)
    item = lib / "Ann Author" / "Novel"
    full = (item / "Novel.m4b").read_bytes()

    make_m4b(out / "novel_chapters_2" / "novel.m4b", [("Two", 1)])
    plans = adopt(
        out,
        lib,
        [books],
        apply=True,
        adoption=Adoption(replace_item=True),
        echo=lambda s: None,
    )
    assert len(plans) == 1
    assert (item / "Novel.m4b").read_bytes() != full
    assert json.loads((item / MANIFEST).read_text())["selection"] == "2"
    assert not (out / "novel_chapters_2" / "novel.m4b").exists()


@needs_ffmpeg
def test_re_adopting_the_same_selection_updates_its_item(tmp_path):
    """One rule decides in both commands: the chapters match, so the item is
    re-published without --replace-item, as a convert run would be."""
    books = tmp_path / "books"
    _epub(books / "Novel.epub", "Novel", "Ann Author")
    out = tmp_path / "out"
    lib = tmp_path / "lib"
    make_m4b(out / "novel_chapters_2" / "novel.m4b", [("Two", 1)])
    adopt(out, lib, [books], apply=True, echo=lambda s: None)
    item = lib / "Ann Author" / "Novel"
    first = (item / "Novel.m4b").read_bytes()

    make_m4b(out / "novel_chapters_2" / "novel.m4b", [("Two", 3)])
    plans = adopt(out, lib, [books], apply=True, echo=lambda s: None)
    assert len(plans) == 1
    assert (item / "Novel.m4b").read_bytes() != first
    assert json.loads((item / MANIFEST).read_text())["selection"] == "2"


@needs_ffmpeg
def test_cli_passes_replace_item_to_adopt(tmp_path):
    books = tmp_path / "books"
    _epub(books / "Novel.epub", "Novel", "Ann Author")
    out = tmp_path / "out"
    lib = tmp_path / "lib"
    make_m4b(out / "novel" / "novel.m4b", [("One", 1), ("Two", 1)])
    CliRunner().invoke(
        cli,
        [
            "publish",
            "--adopt",
            "--apply",
            "-o",
            str(out),
            "--library-root",
            str(lib),
            "--ebooks",
            str(books),
        ],
    )
    make_m4b(out / "novel_chapters_2" / "novel.m4b", [("Two", 1)])
    result = CliRunner().invoke(
        cli,
        [
            "publish",
            "--adopt",
            "--apply",
            "--replace-item",
            "-o",
            str(out),
            "--library-root",
            str(lib),
            "--ebooks",
            str(books),
        ],
    )
    assert result.exit_code == 0, result.output
    item = lib / "Ann Author" / "Novel"
    assert json.loads((item / MANIFEST).read_text())["selection"] == "2"
