"""Rendition kinds: what a Library item is relative to its book.

* A Book rendition (``audiobook`` or ``direct`` task) is the book itself and
  holds the Source ebook. An ``audiobook`` rendition speaks an LLM Script, so it
  carries the ``llm-script`` tag; ``direct`` is verbatim and carries none.
* A Derived work (``podcast``, ``summary``, ``lecture``, ``meditation``, or any
  other task) is its own item titled ``Title (Task)``, tagged with the task,
  with no ebook, so it never merges into the book's item.
* A Translated rendition takes the target language, is tagged
  ``translated-from-<lang>``, and lives in ``Title [<lang>]``. Its title
  arrives here already translated (see ``audify.library.translation``).

See CONTEXT.md, "Library delivery".
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional

from audify.library.metadata import BookMetadata, normalize_language

BOOK_TASKS = frozenset({"audiobook", "direct"})
LLM_SCRIPT_TAG = "llm-script"


def rendition_kind(task: str) -> str:
    """The rendition kind used in the Item identity.

    ``audiobook`` and ``direct`` are both the book itself, so they share the
    kind ``book``: a book has one Book rendition per language, and running the
    other task re-publishes that item instead of creating a second one.
    """
    task = (task or "audiobook").lower()
    return "book" if task in BOOK_TASKS else task


@dataclass(frozen=True)
class Rendition:
    """Book metadata adjusted for one rendition, plus how to publish it.

    It carries every consequence of one rendition decision, so the folder
    name and the Item identity are derived from a single value and cannot
    disagree (the Item identity uses ``rendition_kind(task)`` and
    ``translation_target``, the folder name uses ``folder_title``).
    """

    metadata: BookMetadata
    folder_title: str
    include_ebook: bool
    # The task that produced the audio ("audiobook", "podcast", ...).
    task: str = "audiobook"
    # The language the audio was translated into, None when it was not.
    translation_target: Optional[str] = None

    @property
    def kind(self) -> str:
        """The rendition kind the Item identity is recorded with."""
        return rendition_kind(self.task)


def translation_target(
    translate_to: Optional[str], source_language: str
) -> Optional[str]:
    """The language a run was translated into, or None when it was not.

    *source_language* is the language the run reads the book in: ``-l``, or
    the ebook's own declaration when the run named none. Translating into
    that language (``en`` for a run reading English) is no translation: the
    run is the book itself.

    This is the one answer to "is this run translated", and it is computed
    once per run, at the entry point that knows both values. Every
    consequence follows from it: whether the sentences are translated before
    synthesis, whether the titles and the chapter announcements are, the
    language the Library item records, its ``translated-from-`` tag, its
    folder suffix and its Item identity. An ebook that declares a language
    its text is not in (common) therefore changes none of them.
    """
    if not translate_to:
        return None
    if normalize_language(translate_to) == normalize_language(source_language):
        return None
    return translate_to


def _add_tag(tags: list[str], tag: str) -> list[str]:
    return tags if tag in tags else [*tags, tag]


def apply_rendition(
    metadata: BookMetadata,
    task: str,
    requires_llm: bool,
    translate_to: Optional[str] = None,
) -> Rendition:
    """Adjust *metadata* for the rendition produced by *task*.

    Args:
        metadata: Book metadata of the source book (not modified).
        task: The task name that produced the audio.
        requires_llm: Whether the audio speaks an LLM-rewritten Script.
        translate_to: The run's translation target, as
            :func:`translation_target` decided it: a language when the audio
            was translated, None when it was not. It is taken as given here,
            because the caller is the one place that knows what language the
            run read the book in.
    """
    task = (task or "audiobook").lower()
    tags = list(metadata.tags)
    title = metadata.title
    is_book = task in BOOK_TASKS

    if is_book:
        if requires_llm:
            tags = _add_tag(tags, LLM_SCRIPT_TAG)
    else:
        title = f"{metadata.title} ({task.capitalize()})"
        tags = _add_tag(tags, task)

    language = metadata.language
    folder_title = title
    if translate_to:
        if metadata.language:
            tags = _add_tag(tags, f"translated-from-{metadata.language}")
        language = translate_to
        folder_title = f"{title} [{translate_to}]"

    adjusted = dataclasses.replace(
        metadata,
        title=title,
        tags=tags,
        language=language,
        provenance=dict(metadata.provenance),
    )
    adjusted.mark("audify", ["tags"])
    return Rendition(
        metadata=adjusted,
        folder_title=folder_title,
        include_ebook=is_book,
        task=task,
        translation_target=translate_to,
    )
