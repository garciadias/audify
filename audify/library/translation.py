"""Titles of a translated rendition: translated once, kept in the work folder.

A run with ``--translate`` speaks the target language, so the book title and
the chapter titles the player shows are translated too. Each distinct text is
sent to the LLM once; the result is cached in ``translations.<lang>.json``
inside the book's work folder, keyed by the source text. Resumes,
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
from pathlib import Path
from typing import Callable, Sequence

from audify.library.metadata import BookMetadata
from audify.translate import TranslationError

logger = logging.getLogger(__name__)

CACHE_VERSION = 1
# Fields that hold text in the book's language. Authors are names, not
# translated; an "llm" field was written in the target language already.
TRANSLATED_FIELDS = ("title", "subtitle", "description")
_KEEP = ("override", "llm")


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
        self._texts = self._load()

    def _load(self) -> dict[str, str]:
        if not self.cache_path.is_file():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            texts = data["texts"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning(f"Ignoring unreadable {self.cache_path}: {e}")
            return {}
        if not isinstance(texts, dict):
            logger.warning(f"Ignoring {self.cache_path}: no texts mapping")
            return {}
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
        return usable

    def _save(self) -> None:
        payload = {"version": CACHE_VERSION, "texts": self._texts}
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

    def translate(self, text: str) -> str:
        """*text* in the target language, or *text* itself when that failed."""
        if not text.strip():
            return text
        if text in self._texts:
            return self._texts[text]
        try:
            translated = self._translate(text).strip()
        except TranslationError as e:
            logger.warning(f"No translation for {text!r}: {e}. Keeping it as is.")
            return text
        if not translated:
            logger.warning(f"Empty translation for {text!r}; keeping it as is.")
            return text
        self._texts[text] = translated
        try:
            self._save()
        except OSError as e:
            # The cache is an optimisation: its persistence must never decide
            # whether a run produces audio. The value is in memory already.
            logger.warning(
                f"Could not write {self.cache_path}: {e}. "
                "Keeping this translation for the current run only."
            )
        return translated

    def translate_all(self, texts: Sequence[str]) -> list[str]:
        return [self.translate(text) for text in texts]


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
        translated = translator.translate(value)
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
