"""Book metadata resolution: the one order the sources are consulted in.

CONTEXT.md fixes the precedence (Metadata override, then Source ebook, then
catalogue, then LLM), the policy of each rung (fill gaps only; a factual
field stays empty rather than be invented; every filled field records its
provenance) and the shape of the result (one ISO 639-1 language code,
display-name authors, a title taken from the file name when no source has
one, a cover that is only ever found, never generated). A title the override
cleared on purpose is the one field that stays empty: the override wins over
every source, including the file name, and publish names such an item after
its Source ebook instead.

One module implements each source: :mod:`audify.library.metadata` reads the
Source ebook, :mod:`audify.library.override` a person's corrections,
:mod:`audify.library.catalogue` rung 1 of Metadata enrichment and
:mod:`audify.library.inference` rung 2. This module is the only place that
orders them, so a caller states two things, what the book is
(:class:`BookSource`) and which rungs may run (:class:`Enrichment`), and
needs to know nothing else. Resolution never fails a run: a rung that
raises leaves the fields it would have filled empty.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from ebooklib import epub

from audify.library.catalogue import (
    CatalogueRecord,
    Fetcher,
    enrich_from_catalogues,
    fetch_cover,
    http_fetch,
)
from audify.library.inference import Generate, infer_text_fields
from audify.library.metadata import (
    BookMetadata,
    book_metadata_from_epub,
    book_metadata_from_pdf,
    is_placeholder_title,
    normalize_language,
    title_from_filename,
)
from audify.library.override import OVERRIDE_FILE, apply_override, load_override

logger = logging.getLogger(__name__)

# A fetched catalogue cover, written into the Work directory (never into the
# Library root, ADR-0003); publishing copies it in as ``cover.jpg``.
CATALOGUE_COVER = "cover.catalogue.jpg"


@dataclass(frozen=True)
class BookSource:
    """What a caller knows about the book, as data.

    Args:
        ebook: The Source ebook, an EPUB or a PDF. ``None`` when the run has
            no ebook (an audio-only adoption, or a reader that is a double).
        parsed_epub: The already parsed EPUB, when the caller has one. A
            caller that passes it has also already had the chance to take the
            book's cover, so resolution does not look for one again.
        work_dir: The book's folder in the Work directory, where the Metadata
            override is read from.
        narrators: The Narrator, ``Engine (voice)``. There is never a human
            narrator, so it is the caller's to name.
        fallback_title: The title to use when no source has one.
        language: The language the run reads the book in (``-l``, or the
            ebook's own declaration when the run named none). It wins over
            the declaration in the file, which is only a hint: an ebook that
            declares a language its text is not in is common, and the run was
            told what to read. The Metadata override still wins over it.
        cover: A cover the caller already has.
        cover_dir: Where resolution may write a cover it finds. ``None``
            means it may not look for one.
        text: The book's own text, for rung 2. A callable because reading it
            costs a full parse, and most runs never need it.
    """

    ebook: Optional[Path] = None
    parsed_epub: Optional[epub.EpubBook] = None
    work_dir: Optional[Path] = None
    narrators: Sequence[str] = ()
    fallback_title: str = ""
    language: str = ""
    cover: Optional[Path] = None
    cover_dir: Optional[Path] = None
    text: Optional[Callable[[], str]] = None


@dataclass(frozen=True)
class Enrichment:
    """Which rungs of Metadata enrichment a run may use, and through what.

    Both rungs are off by default: a run that says nothing makes no network
    request and no LLM call. The ports are the ones the leaf modules already
    take, so a test injects recorded responses instead of patching a module
    path.

    Args:
        catalogues: Rung 1's catalogues, in order. Empty or ``None`` skips it.
        infer: Rung 2's LLM call. ``None`` skips it.
        fetch: How a catalogue cover is downloaded.
        translate_to: The run's translation language, as
            :func:`audify.library.rendition.translation_target` decided it.
            When it is set, rung 2 writes its fields in that language, the
            language the Translated rendition is in; None means the run is
            not translated and rung 2 writes in the book's own language.
    """

    catalogues: Optional[Sequence[Any]] = None
    infer: Optional[Generate] = None
    fetch: Fetcher = http_fetch
    translate_to: Optional[str] = None

    @classmethod
    def off(cls) -> "Enrichment":
        """No catalogue lookup and no LLM inference."""
        return cls()


@dataclass(frozen=True)
class ResolvedBook:
    """The resolved Book metadata, the chosen cover and what matched it."""

    metadata: BookMetadata
    cover: Optional[Path] = None
    records: Sequence[CatalogueRecord] = field(default_factory=tuple)


def _from_ebook(source: BookSource) -> BookMetadata:
    """Book metadata from the Source ebook, or just the Narrator."""
    narrators = list(source.narrators)
    suffix = source.ebook.suffix.lower() if source.ebook is not None else ""
    if source.parsed_epub is not None:
        return book_metadata_from_epub(source.parsed_epub, narrators=narrators)
    if source.ebook is not None and suffix == ".epub":
        return book_metadata_from_epub(
            epub.read_epub(str(source.ebook)), narrators=narrators
        )
    if source.ebook is not None and suffix == ".pdf":
        return book_metadata_from_pdf(source.ebook, narrators=narrators)
    metadata = BookMetadata(narrators=narrators)
    metadata.mark("audify", ["narrators"])
    return metadata


def _apply_override(metadata: BookMetadata, work_dir: Optional[Path]) -> None:
    """A person's corrections win over every other source."""
    if work_dir is None:
        return
    override = load_override(Path(work_dir) / OVERRIDE_FILE)
    if override:
        apply_override(metadata, override)
        logger.info(f"Applied metadata override: {', '.join(override)}")


def _fill_gaps(metadata: BookMetadata, source: BookSource) -> None:
    """The title and the language the caller supplies, over what the file says.

    A title the override cleared keeps its ``override`` provenance and is
    left empty: clearing a wrong title is how a person says the book has
    none, so refilling it from the file name would ignore them.

    The run's language replaces the ebook's declaration, which is a hint: a
    run told to read a book as English narrates it as English, so the
    Library item says English too, and the one value decides the narration,
    the titles and the Item identity alike. The override still wins.
    """
    if not metadata.title and metadata.provenance.get("title") != "override":
        title = source.fallback_title.strip()
        # A caller's fallback can be a stand-in from data already on disk (an
        # old work folder named "missing title", a PDF generator's
        # "Untitled"), which is not a title: the file name is the better guess.
        if (not title or is_placeholder_title(title)) and source.ebook is not None:
            title = title_from_filename(source.ebook)
        if title:
            metadata.title = title
            metadata.mark("filename", ["title"])
    asked = normalize_language(source.language)
    declared = normalize_language(metadata.language)
    overridden = metadata.provenance.get("language") == "override"
    if asked and asked != declared and not overridden:
        if declared:
            logger.info(
                f"This run reads the book as {asked}; its file declares "
                f"{declared}, which is only a hint."
            )
        metadata.language = asked
        metadata.provenance["language"] = "audify"
    # One code per language in the library, whichever source set it: the
    # override and the caller's own value are both raw strings.
    metadata.language = normalize_language(metadata.language)


def _ebook_cover(ebook: Path, dest_dir: Path) -> Optional[Path]:
    from audify.readers.ebook import EpubReader

    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        return EpubReader(ebook).get_cover_image(dest_dir)
    except Exception as e:
        logger.warning(f"No cover from {ebook.name}: {e}")
        return None


def _resolve_cover(
    metadata: BookMetadata,
    source: BookSource,
    records: Sequence[CatalogueRecord],
    fetch: Fetcher,
) -> Optional[Path]:
    """The cover the caller has, else the ebook's, else rung 1's.

    A cover is never generated (CONTEXT.md), and only rung 1 may supply one.
    """
    if source.cover is not None:
        return source.cover
    if source.cover_dir is None:
        return None
    opened_here = source.parsed_epub is None and source.ebook is not None
    if opened_here and source.ebook is not None:
        if source.ebook.suffix.lower() == ".epub":
            cover = _ebook_cover(source.ebook, source.cover_dir)
            if cover is not None:
                metadata.provenance["cover"] = "ebook"
                return cover
    if records:
        cover = fetch_cover(
            list(records), Path(source.cover_dir) / CATALOGUE_COVER, fetch
        )
        if cover is not None:
            metadata.provenance["cover"] = records[0].source
            return cover
    return None


def _infer(
    metadata: BookMetadata,
    source: BookSource,
    infer: Generate,
    language: Optional[str] = None,
) -> None:
    """Rung 2: Text-derivable fields from the book's own text.

    *language* is the language to write them in, when it is not the book's.
    """
    if source.text is None:
        return
    try:
        text = source.text()
    except Exception as e:
        logger.info(f"Skipping LLM metadata inference: no book text ({e}).")
        return
    infer_text_fields(metadata, text, infer, language=language)


def resolve_book_metadata(
    source: BookSource, enrichment: Enrichment = Enrichment.off()
) -> ResolvedBook:
    """Resolve one book's Book metadata, its cover and the records behind it.

    The order is the precedence CONTEXT.md states: the Source ebook, then the
    Metadata override, then the caller's fallbacks for a title and a language
    nothing supplied, then rung 1 of Metadata enrichment, then rung 2. The
    language is normalised once, before either rung, because an override and
    a fallback are raw strings and rung 2 is prompted in the book's language.
    """
    metadata = _from_ebook(source)
    _apply_override(metadata, source.work_dir)
    _fill_gaps(metadata, source)
    records: Sequence[CatalogueRecord] = ()
    if enrichment.catalogues:
        records = enrich_from_catalogues(metadata, list(enrichment.catalogues))
    cover = _resolve_cover(metadata, source, records, enrichment.fetch)
    if enrichment.infer is not None:
        _infer(metadata, source, enrichment.infer, enrichment.translate_to)
    return ResolvedBook(metadata=metadata, cover=cover, records=records)
