"""Library delivery: Book metadata, its carriers, and Library items.

See the "Library delivery" section of CONTEXT.md for the vocabulary.
"""

from audify.library.metadata import BookMetadata, SeriesEntry, book_metadata_from_epub
from audify.library.resolve import (
    BookSource,
    Enrichment,
    ResolvedBook,
    resolve_book_metadata,
)

__all__ = [
    "BookMetadata",
    "BookSource",
    "Enrichment",
    "ResolvedBook",
    "SeriesEntry",
    "book_metadata_from_epub",
    "resolve_book_metadata",
]
