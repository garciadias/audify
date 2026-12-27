"""Tests for rendition kinds: Book renditions, Derived works, translations."""

import json
from pathlib import Path

import pytest

from audify.library.identity import ItemIdentity
from audify.library.metadata import BookMetadata
from audify.library.publish import publish_library_item
from audify.library.rendition import LLM_SCRIPT_TAG, apply_rendition, rendition_kind
from tests.fixtures.creators import make_creator


def _meta() -> BookMetadata:
    return BookMetadata(
        title="The Three-Body Problem", authors=["Liu Cixin"], language="en"
    )


def test_audiobook_task_is_a_book_rendition_with_llm_script_tag():
    r = apply_rendition(_meta(), task="audiobook", requires_llm=True)
    assert r.metadata.title == "The Three-Body Problem"
    assert r.metadata.tags == [LLM_SCRIPT_TAG]
    assert r.include_ebook is True
    assert r.task == "audiobook"
    assert r.kind == "book"
    assert r.translation_target is None


def test_direct_task_is_verbatim_and_untagged():
    r = apply_rendition(_meta(), task="direct", requires_llm=False)
    assert r.metadata.tags == []
    assert r.include_ebook is True


@pytest.mark.parametrize("task", ["podcast", "summary", "lecture", "meditation"])
def test_other_tasks_are_derived_works(task):
    r = apply_rendition(_meta(), task=task, requires_llm=True)
    assert r.metadata.title == f"The Three-Body Problem ({task.capitalize()})"
    assert r.metadata.tags == [task]
    assert LLM_SCRIPT_TAG not in r.metadata.tags
    assert r.include_ebook is False
    assert r.kind == task


def test_translated_rendition_keeps_title_and_changes_language():
    r = apply_rendition(_meta(), task="audiobook", requires_llm=True, translate_to="pt")
    assert r.metadata.title == "The Three-Body Problem"
    assert r.metadata.language == "pt"
    assert "translated-from-en" in r.metadata.tags
    assert r.folder_title == "The Three-Body Problem [pt]"
    assert r.include_ebook is True
    assert r.translation_target == "pt"


def test_translation_to_the_same_language_is_not_a_translation():
    r = apply_rendition(_meta(), task="audiobook", requires_llm=True, translate_to="en")
    assert r.folder_title == "The Three-Body Problem"
    assert not any(t.startswith("translated-from") for t in r.metadata.tags)
    assert r.translation_target is None


def test_source_metadata_is_not_modified():
    meta = _meta()
    apply_rendition(meta, task="podcast", requires_llm=True, translate_to="pt")
    assert meta.title == "The Three-Body Problem"
    assert meta.tags == []
    assert meta.language == "en"


def _audio(tmp_path: Path, name: str) -> Path:
    path = tmp_path / "work" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(name.encode())
    return path


def _publish(root, tmp_path, ebook, task, llm, lang):
    r = apply_rendition(_meta(), task=task, requires_llm=llm, translate_to=lang)
    return publish_library_item(
        root,
        r.metadata,
        [_audio(tmp_path, f"{task}-{lang}.m4b")],
        source_ebook=ebook if r.include_ebook else None,
        identity=ItemIdentity("v1:same-book", task=rendition_kind(task), language=lang),
        folder_title=r.folder_title,
    )


def test_renditions_of_one_book_are_separate_items(tmp_path):
    root = tmp_path / "library"
    ebook = _audio(tmp_path, "book.epub")
    book = _publish(root, tmp_path, ebook, "audiobook", True, None)
    podcast = _publish(root, tmp_path, ebook, "podcast", True, None)
    translated = _publish(root, tmp_path, ebook, "audiobook", True, "pt")

    assert len({book, podcast, translated}) == 3
    author = root / "Liu Cixin"
    assert book == author / "The Three-Body Problem"
    assert podcast == author / "The Three-Body Problem (Podcast)"
    assert translated == author / "The Three-Body Problem [pt]"
    assert not list(podcast.glob("*.epub"))
    assert (translated / "The Three-Body Problem.epub").exists()


def test_direct_after_audiobook_republishes_the_same_item(tmp_path):
    root = tmp_path / "library"
    ebook = _audio(tmp_path, "book.epub")
    first = _publish(root, tmp_path, ebook, "audiobook", True, None)
    second = _publish(root, tmp_path, ebook, "direct", False, None)

    assert second == first
    data = json.loads((first / "metadata.json").read_text())
    assert LLM_SCRIPT_TAG not in data["tags"]
    assert (first / "The Three-Body Problem.m4b").read_bytes() == b"direct-None.m4b"


def test_rendition_kind():
    assert rendition_kind("audiobook") == "book"
    assert rendition_kind("direct") == "book"
    assert rendition_kind("Podcast") == "podcast"


def test_translating_into_the_source_language_is_the_book_itself():
    """Folder and Item identity agree when --translate names the source
    language, also when the ebook writes it with a region (en-US)."""
    from audify.library.rendition import translation_target

    assert translation_target("en", "en") is None
    assert translation_target("en", "en-US") is None
    assert translation_target("EN-gb", "eng") is None
    assert translation_target("pt", "en") == "pt"
    assert translation_target(None, "en") is None
    assert translation_target("pt", "") == "pt"


def test_creator_identity_has_no_language_for_a_same_language_run(tmp_path):
    from unittest.mock import patch

    creator = make_creator(tmp_path, translate="en", task="direct")
    assert creator.translation_target is None  # set by _build_book_metadata
    with patch("audify.audiobook_creator.book_key_from_epub", return_value="v1:k"):
        identity = creator._item_identity()
    assert identity is not None
    assert identity.language is None
