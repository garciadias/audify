import json

import pytest

from audify.library.metadata import BookMetadata
from audify.library.translation import (
    TitleTranslator,
    translate_metadata,
    translation_cache_path,
)


class FakeLLM:
    """The translation boundary: records each text it is asked to translate."""

    def __init__(self, replies: dict[str, str] | None = None):
        self.calls: list[str] = []
        self.replies = replies or {}

    def __call__(self, text: str) -> str:
        self.calls.append(text)
        return self.replies.get(text, f"EN {text}")


def _cache(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["texts"]


def test_each_title_is_translated_once_and_cached(tmp_path):
    llm = FakeLLM()
    path = translation_cache_path(tmp_path, "en")
    titles = ["第一章", "第二章", "第一章"]

    assert TitleTranslator(path, llm).translate_all(titles) == [
        "EN 第一章",
        "EN 第二章",
        "EN 第一章",
    ]
    # A later run (resume, synthesize-only, re-publish) reads the cache.
    assert TitleTranslator(path, llm).translate_all(titles[:2]) == [
        "EN 第一章",
        "EN 第二章",
    ]
    assert llm.calls == ["第一章", "第二章"]
    assert _cache(path) == {"第一章": "EN 第一章", "第二章": "EN 第二章"}
    assert path.name == "translations.en.json"


def test_an_edited_cache_entry_is_used_as_written(tmp_path):
    path = translation_cache_path(tmp_path, "en")
    path.write_text(
        json.dumps({"version": 1, "texts": {"推荐序一": "Foreword 1"}}),
        encoding="utf-8",
    )
    llm = FakeLLM()
    assert TitleTranslator(path, llm).translate("推荐序一") == "Foreword 1"
    assert llm.calls == []


@pytest.mark.parametrize("reply", ["", "   ", "第一章"])
def test_a_failed_translation_keeps_the_source_and_is_not_cached(tmp_path, reply):
    """translate_sentence returns the source text when the LLM fails."""
    path = translation_cache_path(tmp_path, "en")
    llm = FakeLLM({"第一章": reply})
    assert TitleTranslator(path, llm).translate("第一章") == "第一章"
    assert not path.exists() or "第一章" not in _cache(path)


def test_a_corrupt_cache_is_ignored_with_a_warning(tmp_path, caplog):
    path = translation_cache_path(tmp_path, "en")
    path.write_text("{not json", encoding="utf-8")
    with caplog.at_level("WARNING"):
        translator = TitleTranslator(path, FakeLLM())
    assert translator.translate("第一章") == "EN 第一章"
    assert _cache(path) == {"第一章": "EN 第一章"}
    assert any("translations.en.json" in r.getMessage() for r in caplog.records)


def test_book_text_fields_are_translated_and_the_original_title_kept(tmp_path):
    meta = BookMetadata(
        title="缠斗", subtitle="副标题", description="简介", authors=["翟东升"]
    )
    meta.mark("ebook", ["title", "subtitle", "description", "authors"])
    translate_metadata(meta, TitleTranslator(tmp_path / "t.json", FakeLLM()))
    assert meta.title == "EN 缠斗"
    assert meta.subtitle == "EN 副标题"
    assert meta.description == "EN 简介\n\nOriginal title: 缠斗"
    assert meta.authors == ["翟东升"]  # names are not translated
    assert meta.provenance["title"] == "translated"
    assert meta.provenance["description"] == "translated"


def test_the_original_title_alone_when_there_is_no_description(tmp_path):
    meta = BookMetadata(title="缠斗")
    meta.mark("ebook", ["title"])
    translate_metadata(meta, TitleTranslator(tmp_path / "t.json", FakeLLM()))
    assert meta.description == "Original title: 缠斗"


def test_override_and_llm_fields_are_left_as_they_are(tmp_path):
    """An override always wins; an LLM field is already in the target language."""
    meta = BookMetadata(
        title="Grappling", subtitle="An English subtitle", description="Mine"
    )
    meta.mark("override", ["title", "description"])
    meta.mark("llm", ["subtitle"])
    llm = FakeLLM()
    translate_metadata(meta, TitleTranslator(tmp_path / "t.json", llm))
    assert (meta.title, meta.subtitle, meta.description) == (
        "Grappling",
        "An English subtitle",
        "Mine",
    )
    assert llm.calls == []
