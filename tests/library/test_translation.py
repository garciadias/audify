import errno
import json
from unittest.mock import patch

import pytest

from audify.library.metadata import BookMetadata
from audify.library.translation import (
    TitleTranslator,
    translate_metadata,
    translation_cache_path,
)
from audify.translate import TranslationError


class FakeLLM:
    """The translation boundary: records each text it is asked to translate."""

    def __init__(self, replies: dict[str, str | TranslationError] | None = None):
        self.calls: list[str] = []
        self.replies: dict[str, str | TranslationError] = replies or {}

    def __call__(self, text: str) -> str:
        self.calls.append(text)
        reply = self.replies.get(text, f"EN {text}")
        if isinstance(reply, TranslationError):
            raise reply
        return reply


def _cache(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["texts"]


def _fields(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")).get("fields", {})


def _described(description: str) -> BookMetadata:
    meta = BookMetadata(title="缠斗", description=description)
    meta.mark("ebook", ["title", "description"])
    return meta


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


def test_a_translation_error_keeps_the_source_and_is_not_cached(tmp_path):
    """An unusable LLM must not pin the untranslated text in the cache."""
    path = translation_cache_path(tmp_path, "en")
    llm = FakeLLM({"第一章": TranslationError("Ollama is unreachable")})
    assert TitleTranslator(path, llm).translate("第一章") == "第一章"
    assert not path.exists() or "第一章" not in _cache(path)
    # The next run asks again instead of keeping the source text for good.
    assert TitleTranslator(path, FakeLLM()).translate("第一章") == "EN 第一章"


@pytest.mark.parametrize("reply", ["", "   "])
def test_an_empty_reply_keeps_the_source_and_is_not_cached(tmp_path, reply):
    path = translation_cache_path(tmp_path, "en")
    llm = FakeLLM({"第一章": reply})
    assert TitleTranslator(path, llm).translate("第一章") == "第一章"
    assert not path.exists() or "第一章" not in _cache(path)


@pytest.mark.parametrize("title", ["1", "Kafka", "III"])
def test_a_title_that_translates_to_itself_is_asked_once(tmp_path, title):
    """Numerals, proper nouns and headings already in the target language."""
    path = translation_cache_path(tmp_path, "en")
    llm = FakeLLM({title: title})
    assert TitleTranslator(path, llm).translate_all([title, title]) == [title, title]
    # Resumes, synthesize-only runs and re-publishes make no further calls.
    assert TitleTranslator(path, llm).translate(title) == title
    assert llm.calls == [title]
    assert _cache(path) == {title: title}


@pytest.mark.parametrize("value", ["", "   ", None, 7, []])
def test_a_cache_entry_that_is_not_usable_text_is_a_miss(tmp_path, value, caplog):
    """An entry emptied by hand must not blank the title it names."""
    path = translation_cache_path(tmp_path, "en")
    path.write_text(
        json.dumps({"version": 1, "texts": {"缠斗": value}}), encoding="utf-8"
    )
    llm = FakeLLM()
    with caplog.at_level("WARNING"):
        translator = TitleTranslator(path, llm)
    assert translator.translate("缠斗") == "EN 缠斗"
    assert llm.calls == ["缠斗"]
    assert _cache(path) == {"缠斗": "EN 缠斗"}
    assert any(
        "Ignoring 1 unusable entries" in r.getMessage() for r in caplog.records
    )


def test_an_unusable_entry_does_not_blank_the_published_title(tmp_path):
    """The emptied entry reaches the title, the folder name and metadata.json."""
    path = translation_cache_path(tmp_path, "en")
    path.write_text(
        json.dumps({"version": 1, "texts": {"缠斗": "", "第一章": None}}),
        encoding="utf-8",
    )
    meta = BookMetadata(title="缠斗", description="简介")
    meta.mark("ebook", ["title", "description"])
    translator = TitleTranslator(path, FakeLLM())
    translate_metadata(meta, translator)
    assert meta.title == "EN 缠斗"
    assert translator.translate("第一章") == "EN 第一章"


def test_a_corrupt_cache_is_ignored_with_a_warning(tmp_path, caplog):
    path = translation_cache_path(tmp_path, "en")
    path.write_text("{not json", encoding="utf-8")
    with caplog.at_level("WARNING"):
        translator = TitleTranslator(path, FakeLLM())
    assert translator.translate("第一章") == "EN 第一章"
    assert _cache(path) == {"第一章": "EN 第一章"}
    assert any("translations.en.json" in r.getMessage() for r in caplog.records)


def test_a_cache_that_cannot_be_written_still_returns_the_translation(
    tmp_path, caplog
):
    """The cache is an optimisation; a run must survive not being able to write."""
    path = translation_cache_path(tmp_path, "en")
    (tmp_path / "translations.en.json.tmp").mkdir()  # the rename target is taken
    translator = TitleTranslator(path, FakeLLM())
    with caplog.at_level("WARNING"):
        assert translator.translate("第一章") == "EN 第一章"
    # The value is in memory, so the rest of the run agrees with itself.
    assert translator.translate("第一章") == "EN 第一章"
    assert any(str(path) in r.getMessage() for r in caplog.records)


def test_the_temporary_file_is_removed_when_the_rename_fails(tmp_path):
    path = translation_cache_path(tmp_path, "en")
    translator = TitleTranslator(path, FakeLLM())
    full_disk = OSError(errno.ENOSPC, "No space left on device")
    with patch("audify.library.translation.os.replace", side_effect=full_disk):
        assert translator.translate("第一章") == "EN 第一章"
    assert list(tmp_path.glob("translations.*")) == []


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


BLURB = "本书讲述了一段漫长的历史，" * 8


def test_the_description_is_cached_under_its_field_name(tmp_path):
    """A paragraph makes an unreadable key in a file meant for hand editing."""
    path = translation_cache_path(tmp_path, "en")
    meta = _described(BLURB)
    translate_metadata(meta, TitleTranslator(path, FakeLLM()))

    assert _fields(path)["description"] == {
        "source": BLURB,
        "text": f"EN {BLURB}",
    }
    assert list(_cache(path)) == ["缠斗"]  # titles stay keyed by their text


def test_the_cached_description_is_read_back_without_asking_again(tmp_path):
    path = translation_cache_path(tmp_path, "en")
    translate_metadata(_described(BLURB), TitleTranslator(path, FakeLLM()))

    llm = FakeLLM()
    again = _described(BLURB)
    translate_metadata(again, TitleTranslator(path, llm))
    assert again.description.startswith(f"EN {BLURB}")
    assert llm.calls == []


def test_an_old_cache_keyed_by_the_description_text_still_works(tmp_path):
    """Migrated on read: the translation already paid for is kept and the
    paragraph-long key leaves the file."""
    path = translation_cache_path(tmp_path, "en")
    path.write_text(
        json.dumps(
            {"version": 1, "texts": {"缠斗": "Grappling", BLURB: "A hand edited blurb"}}
        ),
        encoding="utf-8",
    )
    llm = FakeLLM()
    meta = _described(BLURB)
    translate_metadata(meta, TitleTranslator(path, llm))

    assert meta.description.startswith("A hand edited blurb")
    assert llm.calls == []
    assert _fields(path)["description"]["text"] == "A hand edited blurb"
    assert list(_cache(path)) == ["缠斗"]


def test_a_description_the_book_no_longer_has_is_translated_again(tmp_path):
    path = translation_cache_path(tmp_path, "en")
    translate_metadata(_described(BLURB), TitleTranslator(path, FakeLLM()))

    llm = FakeLLM()
    other = _described("另一段简介")
    translate_metadata(other, TitleTranslator(path, llm))
    assert other.description.startswith("EN 另一段简介")
    assert llm.calls == ["另一段简介"]
    assert _fields(path)["description"]["source"] == "另一段简介"


@pytest.mark.parametrize("entry", [{"text": ""}, {"text": None}, "not an entry"])
def test_an_unusable_description_entry_is_a_miss(tmp_path, entry):
    path = translation_cache_path(tmp_path, "en")
    path.write_text(
        json.dumps({"version": 2, "texts": {}, "fields": {"description": entry}}),
        encoding="utf-8",
    )
    meta = _described(BLURB)
    translate_metadata(meta, TitleTranslator(path, FakeLLM()))
    assert meta.description.startswith(f"EN {BLURB}")


def test_a_description_the_llm_cannot_translate_is_kept_and_not_cached(tmp_path):
    path = translation_cache_path(tmp_path, "en")
    llm = FakeLLM({BLURB: TranslationError("Ollama is unreachable")})
    translator = TitleTranslator(path, llm)

    assert translator.translate_field("description", BLURB) == BLURB
    assert not path.exists() or "description" not in _fields(path)
    # An empty field is nothing to translate, and nothing to ask about.
    assert translator.translate_field("description", "  ") == "  "
    assert llm.calls == [BLURB]
