"""Tests for publishing a Library item into the Library root."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from audify.library.metadata import BookMetadata, SeriesEntry
from audify.library.publish import (
    MANIFEST,
    ChapterMark,
    KeepReason,
    PublishAction,
    SelectionConflict,
    abs_metadata,
    apply_publish,
    audio_names,
    check_separate,
    describe_missing_episodes,
    item_missing_episodes,
    item_relative_dir,
    plan_publish,
    publish_item,
    resolve_library_root,
    safe_name,
)
from tests.fixtures.creators import make_creator, tiny_epub
from tests.fixtures.publishing import make_request

ABS_KEYS = {
    "tags",
    "title",
    "subtitle",
    "authors",
    "narrators",
    "series",
    "genres",
    "publishedYear",
    "publishedDate",
    "publisher",
    "description",
    "isbn",
    "asin",
    "language",
    "explicit",
    "abridged",
    "chapters",
}


def _meta(**kw: Any) -> BookMetadata:
    base: dict[str, Any] = dict(
        title="A Ordem do Capital",
        authors=["Clara E. Mattei"],
        narrators=["Kokoro (pf_dora)"],
        language="pt",
        published_date="2023-05-01",
        isbn="9786557171234",
    )
    base.update(kw)
    return BookMetadata(**base)


def _files(tmp_path: Path, *names: str) -> list[Path]:
    out = []
    for name in names:
        path = tmp_path / "work" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"audio:" + name.encode())
        out.append(path)
    return out


def test_item_folder_is_author_series_title():
    assert item_relative_dir(_meta()) == Path("Clara E. Mattei/A Ordem do Capital")
    with_series = _meta(series=[SeriesEntry("Ensaios", "2")])
    assert item_relative_dir(with_series) == Path(
        "Clara E. Mattei/Ensaios/A Ordem do Capital"
    )
    assert item_relative_dir(_meta(authors=[])) == Path(
        "Unknown Author/A Ordem do Capital"
    )


def test_safe_name_strips_unsafe_characters_and_long_names():
    assert safe_name('Title: "Sub" / Part?') == "Title Sub Part"
    assert safe_name("  .hidden. ") == "hidden"
    long = "á" * 200
    assert len(safe_name(long).encode()) <= 120


def test_metadata_json_uses_only_audiobookshelf_keys():
    data = abs_metadata(
        _meta(series=[SeriesEntry("Ensaios", "2")]),
        chapters=[ChapterMark("One", 0.0, 61.25), ChapterMark("Two", 61.25, 90.0)],
    )
    assert set(data) <= ABS_KEYS
    assert data["series"] == ["Ensaios #2"]
    assert data["publishedYear"] == "2023"
    assert data["isbn"] == "9786557171234"
    assert data["language"] == "pt"
    assert data["abridged"] is False
    assert data["chapters"][1] == {"id": 1, "start": 61.25, "end": 90.0, "title": "Two"}
    assert "chapters" not in abs_metadata(_meta())


def test_audio_names_for_single_file_and_parts(tmp_path):
    one = _files(tmp_path, "slug.m4b")
    assert audio_names(_meta(), one) == ["A Ordem do Capital.m4b"]
    parts = _files(tmp_path, "s_part1.m4b", "s_part2.m4b")
    assert audio_names(_meta(), parts) == [
        "A Ordem do Capital - Part 01.m4b",
        "A Ordem do Capital - Part 02.m4b",
    ]


def test_a_cleared_title_is_named_after_the_source_ebook(tmp_path):
    """An override that clears the title leaves publish with none to use.

    The item is named after the file the run read, so two titleless books by
    one author stay two items; the title field itself stays empty, which is
    what clearing it asked for.
    """
    root = tmp_path / "library"
    ebook = tmp_path / "books" / "the_wandering_earth.epub"
    ebook.parent.mkdir(parents=True, exist_ok=True)
    ebook.write_bytes(b"epub")
    request = make_request(
        root,
        _meta(title=""),
        _files(tmp_path, "slug.m4b"),
        source_ebook=ebook,
        book_key="key",
    )

    item = publish_item(request)

    assert item == root / "Clara E. Mattei" / "the_wandering_earth"
    assert (item / "the_wandering_earth.m4b").exists()
    assert (item / "the_wandering_earth.epub").exists()
    written = json.loads((item / "metadata.json").read_text(encoding="utf-8"))
    assert written["title"] is None


def test_a_cleared_title_keeps_the_rendition_suffix(tmp_path):
    """A Translated rendition and a Derived work still get folders of their
    own, and a run with no ebook has nothing left but ``Untitled``."""
    cleared = _meta(title="")
    ebook = tmp_path / "the_wandering_earth.epub"

    assert item_relative_dir(cleared, " [pt]", ebook) == Path(
        "Clara E. Mattei/the_wandering_earth [pt]"
    )
    assert item_relative_dir(cleared, " (Podcast)") == Path(
        "Clara E. Mattei/Untitled (Podcast)"
    )
    assert audio_names(cleared, _files(tmp_path, "slug.m4b"), ebook) == [
        "the_wandering_earth.m4b"
    ]


def test_publish_creates_complete_item(tmp_path):
    root = tmp_path / "library"
    audio = _files(tmp_path, "slug.m4b")
    ebook = _files(tmp_path, "book.epub")[0]
    cover = _files(tmp_path, "cover.png")[0]

    item = publish_item(
        make_request(root, _meta(), audio, source_ebook=ebook, cover=cover)
    )

    assert item == root / "Clara E. Mattei" / "A Ordem do Capital"
    assert sorted(p.name for p in item.iterdir()) == [
        ".audify.json",
        "A Ordem do Capital.epub",
        "A Ordem do Capital.m4b",
        "cover.jpg",
        "metadata.json",
    ]
    data = json.loads((item / "metadata.json").read_text(encoding="utf-8"))
    assert data["title"] == "A Ordem do Capital"
    assert data["narrators"] == ["Kokoro (pf_dora)"]
    # Nothing but the item (and its author folder) is left in the root.
    assert [p.name for p in root.iterdir()] == ["Clara E. Mattei"]


def test_failed_publish_leaves_nothing_in_the_root(tmp_path, monkeypatch):
    root = tmp_path / "library"

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "rename", boom)
    with pytest.raises(OSError, match="disk full"):
        publish_item(make_request(root, _meta(), _files(tmp_path, "a.m4b")))
    assert list(root.iterdir()) == []


def test_existing_item_is_not_overwritten(tmp_path):
    root = tmp_path / "library"
    publish_item(make_request(root, _meta(), _files(tmp_path, "a.m4b")))
    with pytest.raises(FileExistsError):
        publish_item(make_request(root, _meta(), _files(tmp_path, "a.m4b")))


def test_publish_requires_audio(tmp_path):
    with pytest.raises(ValueError, match="No audio"):
        publish_item(make_request(tmp_path / "library", _meta(), []))


def test_library_root_must_be_separate_from_work_dir(tmp_path):
    work = tmp_path / "output"
    with pytest.raises(ValueError, match="overlaps"):
        check_separate(work, work)
    with pytest.raises(ValueError, match="overlaps"):
        check_separate(work / "library", work)
    with pytest.raises(ValueError, match="overlaps"):
        check_separate(tmp_path, work)
    check_separate(tmp_path / "library", work)


def test_library_root_from_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("AUDIFY_LIBRARY_ROOT", raising=False)
    assert resolve_library_root(None) is None
    monkeypatch.setenv("AUDIFY_LIBRARY_ROOT", str(tmp_path / "env"))
    assert resolve_library_root(None) == (tmp_path / "env").resolve()
    assert resolve_library_root(tmp_path / "x") == (tmp_path / "x").resolve()


def test_creator_publishes_after_m4b(tmp_path):
    """create_m4b's last step publishes the finished M4B with its Source ebook."""
    creator = make_creator(
        tmp_path,
        source=tiny_epub(
            tmp_path, title="A Ordem do Capital", authors=["Clara E. Mattei"]
        ),
        library_root=tmp_path / "library",
        book_metadata=_meta(),
        m4b_outputs=_files(tmp_path, "slug.m4b"),
        cover_image_path=None,
    )

    item = creator._publish_library_item()

    assert item is not None
    assert (item / "A Ordem do Capital.m4b").exists()
    assert (item / "A Ordem do Capital.epub").exists()
    manifest = json.loads((item / ".audify.json").read_text())
    assert manifest["provenance"] == creator.book_metadata.provenance


def test_creator_without_library_root_publishes_nothing(tmp_path):
    creator = make_creator(tmp_path, m4b_outputs=_files(tmp_path, "slug.m4b"))
    assert creator._publish_library_item() is None


def test_a_downloaded_ebook_is_named_after_the_book(tmp_path):
    root = tmp_path / "library"
    audio = _files(tmp_path, "slug.m4b")
    download = "Ordem{Mattei, Clara}(2023, Boitempo){123} libgen.li.EPUB"
    ebook = _files(tmp_path, download)[0]
    item = publish_item(make_request(root, _meta(), audio, source_ebook=ebook))
    assert (item / "A Ordem do Capital.epub").exists()
    assert json.loads((item / ".audify.json").read_text())["ebook"] == (
        "A Ordem do Capital.epub"
    )


def test_soft_hyphens_are_removed_from_text_fields():
    from audify.library.metadata import _clean

    assert _clean("pub\u00adlic <b>life</b>") == "public life"


def _creator_with_item(tmp_path, **attrs):
    return make_creator(
        tmp_path,
        source=tiny_epub(
            tmp_path, title="A Ordem do Capital", authors=["Clara E. Mattei"]
        ),
        library_root=tmp_path / "library",
        book_metadata=_meta(),
        cover_image_path=None,
        **attrs,
    )


def test_creator_does_not_publish_a_selection_over_the_full_book(tmp_path, caplog):
    from unittest.mock import patch

    full = _creator_with_item(tmp_path, m4b_outputs=_files(tmp_path / "a", "a.m4b"))
    with patch("audify.audiobook_creator.book_key_from_epub", return_value="v1:k"):
        item = full._publish_library_item()
        assert item is not None
        before = (item / "A Ordem do Capital.m4b").read_bytes()
        part = _creator_with_item(
            tmp_path,
            m4b_outputs=[_file_with(tmp_path / "b" / "b.m4b", b"part")],
            chapter_selection=[3, 4, 5],
        )
        with caplog.at_level("ERROR"):
            assert part._publish_library_item() is None
        assert (item / "A Ordem do Capital.m4b").read_bytes() == before
        assert any("--replace-item" in r.getMessage() for r in caplog.records)

        part.replace_item = True
        assert part._publish_library_item() == item
    assert (item / "A Ordem do Capital.m4b").read_bytes() == b"part"
    manifest = json.loads((item / ".audify.json").read_text())
    assert manifest["selection"] == "3-5"


def _file_with(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


# --- the plan ------------------------------------------------------------


def _request(tmp_path: Path, audio: list[Path], **kw: Any):
    """A request against ``tmp_path/library``, for a book already keyed."""
    metadata = kw.pop("metadata", None) or _meta()
    kw.setdefault("book_key", "v1:plan")
    return make_request(tmp_path / "library", metadata, audio, **kw)


def _contents(item: Path) -> set[str]:
    return {p.name for p in item.iterdir()} - {MANIFEST}


def test_a_plan_writes_exactly_what_it_promised(tmp_path):
    request = _request(
        tmp_path,
        _files(tmp_path, "slug.m4b"),
        source_ebook=_files(tmp_path, "book.epub")[0],
        cover=_files(tmp_path, "cover.png")[0],
    )
    plan = plan_publish(request)

    assert plan.action is PublishAction.CREATE
    assert plan.target == Path("Clara E. Mattei/A Ordem do Capital")
    assert plan.existing is None
    assert not (tmp_path / "library").exists()  # planning writes nothing

    item = apply_publish(plan)
    assert item == request.library_root / plan.target
    assert _contents(item) == set(plan.writes)


def test_a_republish_plan_names_every_file_it_replaces_keeps_and_deletes(tmp_path):
    """The dry run of a Re-publish is the whole change, deletions included."""
    first = apply_publish(
        plan_publish(
            _request(
                tmp_path,
                _files(tmp_path, "a.m4b"),
                cover=_file_with(tmp_path / "first.png", b"first cover"),
            )
        )
    )
    (first / "cover.jpg").write_bytes(b"my own cover")  # a hand edit
    (first / "notes.txt").write_text("mine")  # never Audify's

    plan = plan_publish(
        _request(
            tmp_path,
            [_file_with(tmp_path / "b" / "b.m4b", b"audio-2")],
            metadata=_meta(title="Renamed"),
            cover=_files(tmp_path, "cover.png")[0],
        )
    )

    assert plan.action is PublishAction.REPUBLISH
    assert plan.existing == first
    assert plan.target == Path("Clara E. Mattei/A Ordem do Capital")
    assert set(plan.writes) == {"Renamed.m4b", "metadata.json"}
    assert plan.keeps["cover.jpg"].reason is KeepReason.HAND_EDITED
    assert list(plan.deletes) == ["A Ordem do Capital.m4b"]
    assert "delete: A Ordem do Capital.m4b" in plan.describe()

    item = apply_publish(plan)
    assert item == first
    assert _contents(item) == (set(plan.writes) | set(plan.keeps) | {"notes.txt"})
    assert "A Ordem do Capital.m4b" not in _contents(item)
    assert (item / "cover.jpg").read_bytes() == b"my own cover"


def test_a_refusing_plan_changes_nothing_and_says_why(tmp_path):
    apply_publish(plan_publish(_request(tmp_path, _files(tmp_path, "a.m4b"))))
    plan = plan_publish(
        _request(tmp_path, _files(tmp_path, "a.m4b"), selection="3-5")
    )

    assert plan.action is PublishAction.REFUSE
    assert plan.refusal is not None
    assert "the whole book" in plan.refusal
    assert plan.writes == {}
    assert plan.describe().startswith("refused:")
    with pytest.raises(SelectionConflict, match="the whole book"):
        apply_publish(plan)


def test_a_rendition_without_an_ebook_never_carries_one(tmp_path):
    """A Derived work holds no ebook, whichever ebook the run was made from."""
    request = _request(
        tmp_path,
        _files(tmp_path, "pod.m4b"),
        source_ebook=_files(tmp_path, "book.epub")[0],
        include_ebook=False,
        task="podcast",
    )
    plan = plan_publish(request)
    assert request.ebook is None
    assert plan.ebook is None
    assert not [name for name in plan.writes if name.endswith(".epub")]
    assert plan.identity is not None
    assert plan.identity.task == "podcast"


# --- an incomplete book --------------------------------------------------


def test_a_book_with_a_gap_is_published_and_marked_incomplete(tmp_path):
    """The audio reaches the library; the item says which Episodes it lacks."""
    item = publish_item(
        _request(tmp_path, _files(tmp_path, "slug.m4b"), missing_episodes=[3, 2])
    )

    assert (item / "A Ordem do Capital.m4b").exists()
    manifest = json.loads((item / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["missing_episodes"] == [2, 3]
    assert manifest["manifest_version"] == 1
    assert item_missing_episodes(item) == (2, 3)
    assert describe_missing_episodes(item_missing_episodes(item)) == (
        "Episodes 2, 3 are missing"
    )


def test_a_complete_re_publish_clears_the_incomplete_mark(tmp_path):
    """The book was narrated in full the second time, so the mark goes."""
    item = publish_item(
        _request(tmp_path, _files(tmp_path, "slug.m4b"), missing_episodes=[2])
    )
    assert item_missing_episodes(item) == (2,)

    again = publish_item(
        _request(tmp_path, [_file_with(tmp_path / "b" / "b.m4b", b"whole")])
    )

    assert again == item
    assert item_missing_episodes(item) == ()
    assert "missing_episodes" not in json.loads((item / MANIFEST).read_text())


def test_an_item_that_says_nothing_about_its_episodes_is_whole(tmp_path):
    """An item from before the field, or with junk in it, reads as complete."""
    item = tmp_path / "item"
    item.mkdir()
    assert item_missing_episodes(item) == ()
    (item / MANIFEST).write_text(json.dumps({"folder": "A/B"}))
    assert item_missing_episodes(item) == ()
    (item / MANIFEST).write_text(json.dumps({"missing_episodes": "two"}))
    assert item_missing_episodes(item) == ()
    (item / MANIFEST).write_text(json.dumps({"missing_episodes": [2, "x", 1]}))
    assert item_missing_episodes(item) == (1, 2)
    assert describe_missing_episodes([4]) == "Episode 4 is missing"


def test_a_run_with_a_gap_publishes_an_item_marked_incomplete(tmp_path, caplog):
    """End to end: the Episodes on disk decide what the manifest records."""
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    (episodes / "episode_001.mp3").write_bytes(b"audio")
    (episodes / "episode_003.mp3").write_bytes(b"audio")
    creator = _creator_with_item(
        tmp_path,
        m4b_outputs=_files(tmp_path, "slug.m4b"),
        episodes_path=episodes,
    )

    with caplog.at_level("WARNING"):
        item = creator._publish_library_item()

    assert item is not None
    assert item_missing_episodes(item) == (2,)
    assert any("Episode 2 is missing" in r.getMessage() for r in caplog.records)
