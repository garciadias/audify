"""Tests for the Book key, the Item manifest, and Re-publish."""

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from audify.library.identity import (
    KEY_VERSION,
    ItemIdentity,
    book_key_from_epub,
    book_key_from_text,
)
from audify.library.metadata import BookMetadata
from audify.library.publish import (
    MANIFEST,
    apply_publish,
    find_library_item,
    plan_publish,
    publish_item,
)
from tests.fixtures.books import Chapter, make_epub
from tests.fixtures.publishing import make_request


def _write_epub(path: Path, title: str, author: str, text: str) -> Path:
    return make_epub(
        path,
        identifier="urn:uuid:fixed",
        title=title,
        language="en",
        authors=[author],
        chapters=[
            Chapter(
                title="One", content=f"<h1>One</h1><p>{text}</p>", file_name="one.xhtml"
            )
        ],
        nav_in_spine=True,
    )


def _file(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _meta(**kw: Any) -> BookMetadata:
    base: dict[str, Any] = {"title": "The Book", "authors": ["Ann Author"]}
    base.update(kw)
    return BookMetadata(**base)


def test_metadata_edit_keeps_the_book_key(tmp_path):
    a = _write_epub(tmp_path / "a.epub", "Old Title", "Old Author", "Same text.")
    b = _write_epub(tmp_path / "b.epub", "New Title", "New Author", "Same text.")
    assert a.read_bytes() != b.read_bytes()
    assert book_key_from_epub(a) == book_key_from_epub(b)


def test_different_text_changes_the_book_key(tmp_path):
    a = _write_epub(tmp_path / "a.epub", "T", "A", "First edition text.")
    b = _write_epub(tmp_path / "b.epub", "T", "A", "Revised edition text.")
    assert book_key_from_epub(a) != book_key_from_epub(b)


def test_book_key_is_deterministic_and_versioned(tmp_path):
    a = _write_epub(tmp_path / "a.epub", "T", "A", "Text.")
    assert book_key_from_epub(a) == book_key_from_epub(a)
    assert book_key_from_epub(a).startswith(f"v{KEY_VERSION}:")
    assert book_key_from_text("a  b\n c") == book_key_from_text("a b c")


@pytest.fixture
def first_publish(tmp_path):
    root = tmp_path / "library"
    ebook = _file(tmp_path / "work" / "book.epub", b"ebook")
    cover = _file(tmp_path / "work" / "cover.jpg", b"cover-1")
    audio = _file(tmp_path / "work" / "book.m4b", b"audio-1")
    identity = ItemIdentity(book_key="v1:abc", task="book")
    item = publish_item(
        make_request(
            root,
            _meta(),
            [audio],
            source_ebook=ebook,
            cover=cover,
            book_key=identity.book_key,
        )
    )
    return root, item, identity, tmp_path


def test_manifest_records_identity_folder_and_hashes(first_publish):
    root, item, identity, _ = first_publish
    manifest = json.loads((item / MANIFEST).read_text())
    assert manifest["identity"]["book_key"] == "v1:abc"
    assert manifest["identity"]["key_version"] == KEY_VERSION
    assert manifest["folder"] == "Ann Author/The Book"
    assert manifest["ebook"] == "The Book.epub"
    assert set(manifest["files"]) == {
        "The Book.m4b",
        "The Book.epub",
        "cover.jpg",
        "metadata.json",
    }
    assert find_library_item(root, identity) == item


def test_republish_keeps_the_folder_when_title_and_author_change(first_publish):
    root, item, identity, tmp_path = first_publish
    audio = _file(tmp_path / "work2" / "book.m4b", b"audio-2")
    again = publish_item(
        make_request(
            root,
            _meta(title="Renamed", authors=["Clara E. Mattei"]),
            [audio],
            source_ebook=tmp_path / "work" / "book.epub",
            book_key=identity.book_key,
        )
    )
    assert again == item
    data = json.loads((item / "metadata.json").read_text())
    assert data["title"] == "Renamed"
    assert data["authors"] == ["Clara E. Mattei"]
    assert (item / "Renamed.m4b").read_bytes() == b"audio-2"
    # The old audio file name was Audify's and unmodified, so it is gone.
    assert not (item / "The Book.m4b").exists()
    # No second item anywhere in the library.
    assert len(list(root.rglob(MANIFEST))) == 1
    assert not (root / "Clara E. Mattei").exists()


def test_hand_replaced_cover_survives_republish(first_publish, caplog):
    root, item, identity, tmp_path = first_publish
    (item / "cover.jpg").write_bytes(b"my-own-cover")
    new_cover = _file(tmp_path / "work2" / "cover.jpg", b"cover-2")
    with caplog.at_level(logging.WARNING):
        publish_item(
            make_request(
                root,
                _meta(),
                [_file(tmp_path / "work2" / "book.m4b", b"audio-2")],
                source_ebook=tmp_path / "work" / "book.epub",
                cover=new_cover,
                book_key=identity.book_key,
            )
        )
    assert (item / "cover.jpg").read_bytes() == b"my-own-cover"
    assert "cover.jpg" in caplog.text
    assert "edited by hand" in caplog.text
    manifest = json.loads((item / MANIFEST).read_text())
    assert "cover.jpg" not in manifest["files"]  # it is the user's from now on


def test_unmodified_files_are_replaced(first_publish):
    root, item, identity, tmp_path = first_publish
    publish_item(
        make_request(
            root,
            _meta(),
            [_file(tmp_path / "work2" / "book.m4b", b"audio-2")],
            source_ebook=tmp_path / "work" / "book.epub",
            cover=_file(tmp_path / "work2" / "cover.jpg", b"cover-2"),
            book_key=identity.book_key,
        )
    )
    assert (item / "The Book.m4b").read_bytes() == b"audio-2"
    assert (item / "cover.jpg").read_bytes() == b"cover-2"


def test_republish_never_deletes_the_source_ebook(first_publish):
    root, item, identity, tmp_path = first_publish
    publish_item(
        make_request(
            root,
            _meta(),
            [_file(tmp_path / "work2" / "book.m4b", b"audio-2")],
            source_ebook=None,
            book_key=identity.book_key,
        )
    )
    assert (item / "The Book.epub").read_bytes() == b"ebook"


def test_files_audify_did_not_write_are_untouched(first_publish):
    root, item, identity, tmp_path = first_publish
    (item / "notes.txt").write_text("mine")
    publish_item(
        make_request(
            root,
            _meta(),
            [_file(tmp_path / "work2" / "book.m4b", b"audio-2")],
            book_key=identity.book_key,
        )
    )
    assert (item / "notes.txt").read_text() == "mine"


def test_other_rendition_is_a_separate_item(first_publish):
    root, item, identity, tmp_path = first_publish
    podcast = ItemIdentity(book_key=identity.book_key, task="podcast")
    other = publish_item(
        make_request(
            root,
            _meta(title="The Book (Podcast)"),
            [_file(tmp_path / "work3" / "p.m4b", b"pod")],
            book_key=podcast.book_key,
            task="podcast",
        )
    )
    assert other != item
    assert find_library_item(root, podcast) == other
    assert find_library_item(root, identity) == item


def test_folder_without_manifest_is_never_overwritten(tmp_path):
    root = tmp_path / "library"
    (root / "Ann Author" / "The Book").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        publish_item(
            make_request(
                root,
                _meta(),
                [_file(tmp_path / "work" / "a.m4b", b"a")],
                book_key="v1:new",
            )
        )


def test_republish_keeps_the_ebook_name_an_item_already_has(first_publish):
    """Items published before ebooks were renamed keep their file name, so
    a re-publish never leaves two ebooks in one folder."""
    root, item, identity, tmp_path = first_publish
    (item / "The Book.epub").rename(item / "book.epub")
    manifest = json.loads((item / MANIFEST).read_text())
    manifest["ebook"] = "book.epub"
    manifest["files"]["book.epub"] = manifest["files"].pop("The Book.epub")
    (item / MANIFEST).write_text(json.dumps(manifest))

    publish_item(
        make_request(
            root,
            _meta(),
            [_file(tmp_path / "work2" / "book.m4b", b"audio-2")],
            source_ebook=tmp_path / "work" / "book.epub",
            book_key=identity.book_key,
        )
    )
    assert sorted(p.name for p in item.glob("*.epub")) == ["book.epub"]
    assert json.loads((item / MANIFEST).read_text())["ebook"] == "book.epub"


def _legacy_same_language_item(root: Path, tmp_path: Path, folder_title: str) -> Path:
    """An item published before translation_target: --translate en on an en
    book recorded "en" as the identity language, where a run now records
    none."""
    return publish_item(
        make_request(
            root,
            _meta(language="en"),
            [_file(tmp_path / "w1" / "book.m4b", b"audio-1")],
            book_key="v1:abc",
            translate_to="en",
            folder_title=folder_title,
        )
    )


def test_a_legacy_same_language_identity_is_not_recognised(tmp_path):
    """The fallback that matched it is gone, so the book's own folder is in
    the way and nothing is published over it."""
    root = tmp_path / "library"
    item = _legacy_same_language_item(root, tmp_path, "The Book")
    canonical = ItemIdentity("v1:abc", "book", None)
    assert find_library_item(root, canonical) is None
    with pytest.raises(FileExistsError, match="already exists"):
        publish_item(
            make_request(
                root,
                _meta(language="en"),
                [_file(tmp_path / "w2" / "book.m4b", b"audio-2")],
                book_key="v1:abc",
            )
        )
    assert (item / "The Book.m4b").read_bytes() == b"audio-1"


def test_a_legacy_same_language_item_named_apart_becomes_a_second_item(tmp_path):
    """Older runs named such a folder ``Title [en]``, so today's run finds
    neither the identity nor the folder and the library gains a duplicate."""
    root = tmp_path / "library"
    item = _legacy_same_language_item(root, tmp_path, "The Book [en]")
    again = publish_item(
        make_request(
            root,
            _meta(language="en"),
            [_file(tmp_path / "w2" / "book.m4b", b"audio-2")],
            book_key="v1:abc",
        )
    )
    assert again != item
    assert len(list(root.rglob(MANIFEST))) == 2
    assert json.loads((item / MANIFEST).read_text())["identity"]["language"] == "en"


def test_a_hand_corrected_legacy_identity_is_found_again(tmp_path):
    """The correction a library owner can make: clear the identity language
    in the item manifest, and the next publish updates that item."""
    root = tmp_path / "library"
    item = _legacy_same_language_item(root, tmp_path, "The Book")
    manifest = json.loads((item / MANIFEST).read_text())
    manifest["identity"]["language"] = None
    (item / MANIFEST).write_text(json.dumps(manifest))

    again = publish_item(
        make_request(
            root,
            _meta(language="en"),
            [_file(tmp_path / "w2" / "book.m4b", b"audio-2")],
            book_key="v1:abc",
        )
    )
    assert again == item
    assert len(list(root.rglob(MANIFEST))) == 1


def test_a_real_translation_is_not_taken_for_the_book_itself(tmp_path):
    root = tmp_path / "library"
    translated = publish_item(
        make_request(
            root,
            _meta(language="pt"),
            [_file(tmp_path / "w1" / "book.m4b", b"audio-pt")],
            book_key="v1:abc",
            translate_to="pt",
            folder_title="The Book [pt]",
        )
    )
    original = publish_item(
        make_request(
            root,
            _meta(language="en"),
            [_file(tmp_path / "w2" / "book.m4b", b"audio-en")],
            book_key="v1:abc",
        )
    )
    assert original != translated
    assert original.name == "The Book"
    pt = json.loads((translated / MANIFEST).read_text())
    assert pt["identity"]["language"] == "pt"


def _publish(root, tmp_path, content, **kw):
    work = tmp_path / f"w-{content.decode()}"
    return publish_item(
        make_request(
            root, _meta(), [_file(work / "book.m4b", content)], book_key="v1:sel", **kw
        )
    )


def test_a_different_selection_does_not_replace_an_item(tmp_path):
    from audify.library.publish import SelectionConflict

    root = tmp_path / "library"
    item = _publish(root, tmp_path, b"full")
    assert json.loads((item / MANIFEST).read_text())["selection"] is None
    with pytest.raises(SelectionConflict) as err:
        _publish(root, tmp_path, b"part", selection="3-5")
    assert "the whole book" in str(err.value)
    assert "chapters 3-5" in str(err.value)
    assert "Ann Author/The Book" in str(err.value)
    assert (item / "The Book.m4b").read_bytes() == b"full"
    assert json.loads((item / MANIFEST).read_text())["selection"] is None


def test_the_same_selection_republishes_in_place(tmp_path):
    root = tmp_path / "library"
    item = _publish(root, tmp_path, b"one", selection="2-14")
    again = _publish(root, tmp_path, b"two", selection="2-14")
    assert again == item
    assert (item / "The Book.m4b").read_bytes() == b"two"
    assert json.loads((item / MANIFEST).read_text())["selection"] == "2-14"


def test_replace_overrides_a_different_selection(tmp_path):
    root = tmp_path / "library"
    item = _publish(root, tmp_path, b"full")
    again = _publish(root, tmp_path, b"part", selection="3-5", replace_item=True)
    assert again == item
    assert (item / "The Book.m4b").read_bytes() == b"part"
    assert json.loads((item / MANIFEST).read_text())["selection"] == "3-5"


def test_a_manifest_without_selection_republishes_and_records_it(
    tmp_path, caplog
):
    root = tmp_path / "library"
    item = _publish(root, tmp_path, b"old", selection="2-14")
    manifest = json.loads((item / MANIFEST).read_text())
    del manifest["selection"]  # published before selections were recorded
    (item / MANIFEST).write_text(json.dumps(manifest))
    with caplog.at_level("WARNING"):
        again = _publish(root, tmp_path, b"new", selection="2-14")
    assert again == item
    assert (item / "The Book.m4b").read_bytes() == b"new"
    assert json.loads((item / MANIFEST).read_text())["selection"] == "2-14"
    assert any("selection" in r.getMessage() for r in caplog.records)


def _legacy_adopted(root, tmp_path, source_folder):
    """An item adopted before selections were recorded."""
    item = _publish(root, tmp_path, b"old")
    manifest = json.loads((item / MANIFEST).read_text())
    del manifest["selection"]
    manifest["adopted_from"] = [f"/data/output/{source_folder}/novel.m4b"]
    (item / MANIFEST).write_text(json.dumps(manifest))
    return item


def test_a_legacy_adopted_full_book_refuses_a_selection(tmp_path):
    from audify.library.publish import SelectionConflict

    root = tmp_path / "library"
    item = _legacy_adopted(root, tmp_path, "novel")
    with pytest.raises(SelectionConflict, match="the whole book"):
        _publish(root, tmp_path, b"part", selection="3-5")
    assert (item / "The Book.m4b").read_bytes() == b"old"


def test_a_legacy_adopted_selection_republishes_the_same_chapters(tmp_path):
    root = tmp_path / "library"
    item = _legacy_adopted(root, tmp_path, "novel_chapters_3-5")
    assert _publish(root, tmp_path, b"new", selection="3-5") == item
    assert (item / "The Book.m4b").read_bytes() == b"new"
    assert json.loads((item / MANIFEST).read_text())["selection"] == "3-5"


def test_an_adopted_long_selection_accepts_the_same_chapters(tmp_path):
    """Adopt records a long selection as the folder's digest; a run of the
    same --chapters records the full list and is the same selection."""
    from audify.utils.chapter_selection import (
        folder_selection,
        selection_folder_suffix,
        selection_label,
    )

    numbers = list(range(1, 60, 2))
    root = tmp_path / "library"
    item = _publish(
        root,
        tmp_path,
        b"old",
        selection=folder_selection("novel" + selection_folder_suffix(numbers)),
    )
    again = _publish(root, tmp_path, b"new", selection=selection_label(numbers, None))
    assert again == item
    assert (item / "The Book.m4b").read_bytes() == b"new"


def _translated(root, tmp_path, title, content, authors=("Ann Author",)):
    """Publish the Portuguese rendition of one book, titled *title*."""
    return make_request(
        root,
        _meta(title=title, authors=list(authors), language="pt"),
        [_file(tmp_path / f"w-{content.decode()}" / "book.m4b", content)],
        book_key="v1:abc",
        translate_to="pt",
        folder_title=f"{title} [pt]",
    )


def test_a_republished_translated_item_is_renamed_to_match_its_contents(tmp_path):
    """The first run could not translate the title, so the folder, the audio
    and the metadata disagreed until the folder followed the book."""
    root = tmp_path / "library"
    first = publish_item(_translated(root, tmp_path, "The Book", b"one"))
    assert first == root / "Ann Author" / "The Book [pt]"

    request = _translated(root, tmp_path, "O Livro", b"two", authors=["Ana Autora"])
    plan = plan_publish(request)
    assert "rename: Ann Author/The Book [pt]/" in plan.describe()
    again = apply_publish(plan)

    assert again == root / "Ana Autora" / "O Livro [pt]"
    assert (again / "O Livro.m4b").read_bytes() == b"two"
    assert json.loads((again / "metadata.json").read_text())["title"] == "O Livro"
    assert json.loads((again / MANIFEST).read_text())["folder"] == (
        "Ana Autora/O Livro [pt]"
    )
    assert len(list(root.rglob(MANIFEST))) == 1
    assert not (root / "Ann Author").exists()  # no empty folder left behind


def test_a_translated_item_is_not_renamed_over_an_existing_folder(tmp_path, caplog):
    root = tmp_path / "library"
    item = publish_item(_translated(root, tmp_path, "The Book", b"one"))
    (root / "Ann Author" / "O Livro [pt]").mkdir(parents=True)

    with caplog.at_level(logging.WARNING):
        again = publish_item(_translated(root, tmp_path, "O Livro", b"two"))

    assert again == item
    assert (item / "O Livro.m4b").read_bytes() == b"two"
    assert json.loads((item / MANIFEST).read_text())["folder"] == (
        "Ann Author/The Book [pt]"
    )
    assert any("already exists" in r.getMessage() for r in caplog.records)


def test_an_untranslated_item_is_not_renamed_when_its_title_changes(tmp_path):
    """Only a Translated item follows its title; every other folder is fixed
    at first Publish, so the server keeps the book and its progress."""
    root = tmp_path / "library"
    item = publish_item(
        make_request(
            root,
            _meta(),
            [_file(tmp_path / "w1" / "book.m4b", b"one")],
            book_key="v1:abc",
        )
    )
    again = publish_item(
        make_request(
            root,
            _meta(title="Renamed"),
            [_file(tmp_path / "w2" / "book.m4b", b"two")],
            book_key="v1:abc",
        )
    )
    assert again == item == root / "Ann Author" / "The Book"


def test_a_translated_item_whose_title_is_unchanged_plans_no_rename(tmp_path):
    root = tmp_path / "library"
    item = publish_item(_translated(root, tmp_path, "O Livro", b"one"))
    plan = plan_publish(_translated(root, tmp_path, "O Livro", b"two"))
    assert plan.renamed_from is None
    assert "rename:" not in plan.describe()
    assert apply_publish(plan) == item


def test_a_rename_is_skipped_when_the_folder_is_taken_after_planning(
    tmp_path, caplog
):
    """The library can change between planning and applying, so the rename
    is checked again; the item keeps its folder rather than its contents."""
    root = tmp_path / "library"
    item = publish_item(_translated(root, tmp_path, "The Book", b"one"))
    plan = plan_publish(_translated(root, tmp_path, "O Livro", b"two"))
    (root / "Ann Author" / "O Livro [pt]").mkdir(parents=True)

    with caplog.at_level(logging.WARNING):
        again = apply_publish(plan)
    assert again == item
    assert (item / "O Livro.m4b").read_bytes() == b"two"
    assert json.loads((item / MANIFEST).read_text())["folder"] == (
        "Ann Author/The Book [pt]"
    )
    assert any("Not renaming" in record.getMessage() for record in caplog.records)


def test_a_rename_keeps_an_author_folder_another_item_still_uses(tmp_path):
    root = tmp_path / "library"
    other = publish_item(
        make_request(
            root,
            _meta(title="Another Book"),
            [_file(tmp_path / "w0" / "book.m4b", b"other")],
            book_key="v1:other",
        )
    )
    publish_item(_translated(root, tmp_path, "The Book", b"one"))
    again = publish_item(_translated(root, tmp_path, "O Livro", b"two"))

    assert again == root / "Ann Author" / "O Livro [pt]"
    assert other.exists()  # the shared author folder stays
