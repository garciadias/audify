"""Which language the REST API narrates an upload in.

One rule, written here once and used by every endpoint and every kind of
upload, because the same request used to be answered differently depending on
which file it carried and which path it arrived on (issue #99):

1. the ``language`` field of the request, when it names one;
2. the language the source declares about itself (an EPUB's ``dc:language``;
   a PDF's ``/Lang``, which most documents leave out);
3. the configured default, ``AUDIFY_DEFAULT_LANGUAGE``, ``en`` when unset.

A declaration is a hint about a file audify has not parsed yet, so a file it
cannot read declares nothing and the request carries on: the synthesizer opens
the same file immediately afterwards and reports what is wrong with it, with
the message for that job. A regional declaration such as ``pt-BR`` narrows to
the language audify speaks (``pt``), because voices and phoneme tables are
chosen per language, not per locale.
"""

from pathlib import Path
from typing import Optional

import pypdf
from ebooklib.epub import EpubException

from audify.readers.ebook import EpubReader
from audify.utils.constants import language_default
from audify.utils.logging_utils import get_logger

logger = get_logger(__name__)

# What a file that is not the ebook or the document its name claims raises
# while its declaration is read, plus the absent metadata an ebook without a
# dc:language has. None of them is this function's verdict to deliver.
_UNREADABLE = (
    EpubException,
    OSError,
    IndexError,
    KeyError,
    ValueError,
    pypdf.errors.PdfReadError,
)


def resolve_request_language(form_value: Optional[str], source: Path) -> str:
    """The language a request asking for *source* is narrated in.

    Args:
        form_value: the request's ``language`` field, empty or None when the
            caller named none.
        source: the uploaded file, already stored on disk.

    Returns:
        A language code, never empty: the field, else the source's own
        declaration, else the configured default.
    """
    asked = _narrow(form_value)
    if asked:
        return asked
    return declared_language(source) or language_default()


def declared_language(source: Path) -> Optional[str]:
    """The language *source* declares about itself, or None.

    None means the file says nothing (a PDF with no ``/Lang``, an EPUB with no
    ``dc:language``) or could not be read at all.
    """
    suffix = source.suffix.lower()
    if suffix == ".epub":
        return _narrow(_epub_declaration(source))
    if suffix == ".pdf":
        return _narrow(_pdf_declaration(source))
    return None


def _epub_declaration(source: Path) -> Optional[str]:
    """The ``dc:language`` of the package document, or None."""
    try:
        return EpubReader(source).get_language()
    except _UNREADABLE as exc:
        logger.debug("No language declared by %s: %s", source.name, exc)
        return None


def _pdf_declaration(source: Path) -> Optional[str]:
    """The ``/Lang`` entry of the document catalogue, or None."""
    try:
        with source.open("rb") as handle:
            entry = pypdf.PdfReader(handle).root_object.get("/Lang")
    except _UNREADABLE as exc:
        logger.debug("No language declared by %s: %s", source.name, exc)
        return None
    return str(entry) if entry else None


def _narrow(declared: Optional[str]) -> Optional[str]:
    """A declaration as a language code: ``pt-BR`` and ``pt_BR`` are ``pt``.

    Empty and whitespace-only values are None, so a form field left blank
    falls through to the next step of the rule rather than becoming one.
    """
    if not declared:
        return None
    primary = declared.strip().replace("_", "-").split("-")[0]
    return primary.lower() or None
