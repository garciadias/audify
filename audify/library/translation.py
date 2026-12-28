"""Titles of a translated rendition: translated once, kept in the work folder.

A run with ``--translate`` speaks the target language, so the book title and
the chapter titles the player shows are translated too. Each distinct text is
sent to the LLM once; the result is cached in ``translations.<lang>.json``
inside the book's work folder. Titles are keyed by the source text; a book
field whose text is a paragraph (the description) is kept under the field's
own name instead, so the file stays readable. Resumes,
synthesize-only runs and re-publishes read the cache instead of calling the
LLM again. Editing a value there between runs corrects that translation for
the markers and the metadata of the next run; a title already announced
inside an episode changes only when that episode is made again.

See CONTEXT.md, "Translated rendition".
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from audify.library.metadata import BookMetadata
from audify.translate import TranslationError

logger = logging.getLogger(__name__)

CACHE_VERSION = 2
# Fields that hold text in the book's language. Authors are names, not
# translated; an "llm" field was written in the target language already.
TRANSLATED_FIELDS = ("title", "subtitle", "description")
# Of those, the ones cached under the field's own name rather than under
# their source text: a blurb makes a cache key nobody can read, and a book
# has only one of each.
FIELD_KEYED = frozenset({"description"})
_KEEP = ("override", "llm")


@dataclass(frozen=True)
class FieldTranslation:
    """One book field's translation, and the text it was made from.

    The source travels with it so that a field whose text changed between
    runs (a catalogue blurb replaced by another) is translated again instead
    of keeping the translation of text the book no longer has.
    """

    source: str
    text: str


def translation_cache_path(work_dir: Path, language: str) -> Path:
    """The cache of translations into *language* for the book in *work_dir*."""
    return Path(work_dir) / f"translations.{language}.json"


class TitleTranslator:
    """Translate short texts once per book, through a cache file.

    *translate* sends one text to the LLM and returns its translation; it
    raises ``TranslationError`` when the LLM cannot, as ``translate_text``
    does. Every result is cached, including one equal to the source text (a
    numeral, a proper noun, a heading already in the target language). Only a
    real error is left uncached, so the next run asks again instead of keeping
    the untranslated text for good.
    """

    def __init__(self, cache_path: Path, translate: Callable[[str], str]):
        self.cache_path = cache_path
        self._translate = translate
        self._texts, self._fields = self._load()

    def _load(self) -> tuple[dict[str, str], dict[str, FieldTranslation]]:
        if not self.cache_path.is_file():
            return {}, {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            texts = data["texts"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning(f"Ignoring unreadable {self.cache_path}: {e}")
            return {}, {}
        if not isinstance(texts, dict):
            logger.warning(f"Ignoring {self.cache_path}: no texts mapping")
            return {}, {}
        # The file is advertised for hand editing, so an entry someone
        # emptied, or set to null, is a miss to be asked again. Keeping it
        # would blank the published title and name the folder after nothing.
        usable = {k: v for k, v in texts.items() if isinstance(v, str) and v.strip()}
        dropped = len(texts) - len(usable)
        if dropped:
            logger.warning(
                f"Ignoring {dropped} unusable entries in {self.cache_path}: "
                "a translation has to be a text that is not empty."
            )
        return usable, self._load_fields(data.get("fields"))

    def _load_fields(self, fields: Any) -> dict[str, FieldTranslation]:
        """The field entries whose translation can be used as written."""
        if not isinstance(fields, dict):
            return {}
        loaded: dict[str, FieldTranslation] = {}
        for name, entry in fields.items():
            if not isinstance(entry, dict):
                continue
            text = entry.get("text")
            if not isinstance(text, str) or not text.strip():
                logger.warning(
                    f"Ignoring the {name} entry in {self.cache_path}: "
                    "a translation has to be a text that is not empty."
                )
                continue
            source = entry.get("source")
            loaded[name] = FieldTranslation(
                source=source if isinstance(source, str) else "", text=text
            )
        return loaded

    def _save(self) -> None:
        payload = {
            "version": CACHE_VERSION,
            "texts": self._texts,
            "fields": {
                name: {"source": entry.source, "text": entry.text}
                for name, entry in self._fields.items()
            },
        }
        tmp = self.cache_path.with_name(self.cache_path.name + ".tmp")
        try:
            tmp.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, self.cache_path)
        finally:
            # A run that could not finish the rename must not leave the
            # half-written sibling behind, as publish._write already ensures.
            if tmp.is_file():
                tmp.unlink(missing_ok=True)

    def _store(self) -> None:
        try:
            self._save()
        except OSError as e:
            # The cache is an optimisation: its persistence must never decide
            # whether a run produces audio. The value is in memory already.
            logger.warning(
                f"Could not write {self.cache_path}: {e}. "
                "Keeping this translation for the current run only."
            )

    def _ask(self, text: str) -> Optional[str]:
        """The LLM's translation of *text*, or None when it gave none."""
        try:
            translated = self._translate(text).strip()
        except TranslationError as e:
            logger.warning(f"No translation for {text!r}: {e}. Keeping it as is.")
            return None
        if not translated:
            logger.warning(f"Empty translation for {text!r}; keeping it as is.")
            return None
        return translated

    def translate(self, text: str) -> str:
        """*text* in the target language, or *text* itself when that failed."""
        if not text.strip():
            return text
        if text in self._texts:
            return self._texts[text]
        translated = self._ask(text)
        if translated is None:
            return text
        self._texts[text] = translated
        self._store()
        return translated

    def translate_all(self, texts: Sequence[str]) -> list[str]:
        return [self.translate(text) for text in texts]

    def translate_field(self, field: str, text: str) -> str:
        """*text* in the target language, cached under the name *field*.

        A cache that still keys this field by its own text is migrated the
        first time it is read, which costs nothing a user can see: the
        translation they already have (or corrected by hand) is kept and the
        paragraph-long key leaves the file.
        """
        if not text.strip():
            return text
        cached = self._fields.get(field) or self._adopt_text_keyed(field, text)
        if cached is not None and cached.source == text:
            return cached.text
        translated = self._ask(text)
        if translated is None:
            return text
        self._fields[field] = FieldTranslation(source=text, text=translated)
        self._store()
        return translated

    def _adopt_text_keyed(self, field: str, text: str) -> Optional[FieldTranslation]:
        """Move an entry an older cache kept under *text* itself to *field*."""
        cached = self._texts.pop(text, None)
        if cached is None:
            return None
        entry = FieldTranslation(source=text, text=cached)
        self._fields[field] = entry
        self._store()
        return entry


def translate_metadata(metadata: BookMetadata, translator: TitleTranslator) -> None:
    """Translate the book's text fields in place, keeping the original title.

    Only fields that came from the book (its OPF, a catalogue, the file name)
    are translated: an override always wins, and an "llm" field is already in
    the target language. When the title changes, the description gains an
    ``Original title:`` line, so the book stays findable by its own title.
    """
    source_title = metadata.title
    for name in TRANSLATED_FIELDS:
        value = getattr(metadata, name)
        if not value or metadata.provenance.get(name) in _KEEP:
            continue
        translated = (
            translator.translate_field(name, value)
            if name in FIELD_KEYED
            else translator.translate(value)
        )
        if translated != value:
            setattr(metadata, name, translated)
            metadata.provenance[name] = "translated"
    if metadata.title == source_title:
        return
    if metadata.provenance.get("description") == "override":
        return
    note = f"Original title: {source_title}"
    metadata.description = (
        f"{metadata.description}\n\n{note}" if metadata.description else note
    )
    metadata.mark("audify", ["description"])  # when the note is all there is
