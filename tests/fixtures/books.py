"""Builders for the documents the tests read.

One builder per kind of input, with every difference between two test books
expressed as a keyword, so a reader change behaves the same way in every
module that exercises it. Before these existed, ten slightly different EPUBs
were declared inline: some set a cover, some a table of contents, some an
NCX, and a change that depended on the navigation document passed in one
module and failed in another for reasons unrelated to the behaviour under
test.
"""

from pathlib import Path
from typing import Any, NamedTuple, Optional, Sequence, Union

from ebooklib import epub
from reportlab.pdfgen import canvas


class Chapter(NamedTuple):
    """One EPUB document: its heading, its body and where it is written.

    ``file_name`` defaults to ``chapter<n>.xhtml`` for the n-th chapter.
    ``toc_label`` is the name the table of contents gives the chapter when
    ``toc="links"``; it defaults to ``title``. Real books often disagree
    there (the heading reads "1", the contents read "1 Electric Dreams"),
    which is exactly what the title resolution tests need.
    """

    title: str
    content: str
    file_name: str = ""
    toc_label: str = ""
    lang: str = "en"


def epub_metadata_book(
    *,
    title: Optional[str] = None,
    language: Optional[str] = None,
    authors: Sequence[str] = (),
    identifier: str = "urn:uuid:test",
    cover: Optional[bytes] = None,
    cover_name: str = "cover.jpg",
    date: Optional[str] = None,
    publisher: Optional[str] = None,
    description: Optional[str] = None,
    subjects: Sequence[str] = (),
    isbn: Optional[str] = None,
    series: Optional[str] = None,
    series_index: Optional[str] = None,
) -> epub.EpubBook:
    """A book carrying metadata only: no chapters, no contents, no spine.

    For tests that read the OPF, and as the first half of :func:`build_epub`.
    Every field left at ``None`` or empty is absent from the OPF, so a test
    of a missing field does not have to delete anything afterwards.
    """
    book = epub.EpubBook()
    if cover is not None:
        book.set_cover(cover_name, cover)
    book.set_identifier(identifier)
    if title is not None:
        book.set_title(title)
    if language is not None:
        book.set_language(language)
    for author in authors:
        book.add_author(author)
    for name, value in (
        ("date", date),
        ("publisher", publisher),
        ("description", description),
    ):
        if value is not None:
            book.add_metadata("DC", name, value)
    for subject in subjects:
        book.add_metadata("DC", "subject", subject)
    if isbn is not None:
        book.add_metadata("DC", "identifier", isbn, {"id": "isbn"})
    if series is not None:
        book.add_metadata(
            None, "meta", "", {"name": "calibre:series", "content": series}
        )
        book.add_metadata(
            None,
            "meta",
            "",
            {"name": "calibre:series_index", "content": series_index},
        )
    return book


def build_epub(
    *,
    chapters: Sequence[Chapter] = (),
    toc: Union[str, Sequence[Any], None] = "items",
    ncx: bool = True,
    nav: bool = True,
    nav_in_spine: bool = False,
    **metadata: Any,
) -> epub.EpubBook:
    """A complete book, ready to be written.

    Args:
        chapters: the documents, in reading order.
        toc: ``"items"`` points the contents at the chapter documents,
            ``"links"`` builds a :class:`ebooklib.epub.Link` per chapter from
            its ``toc_label``, ``None`` leaves the book without contents, and
            any other value is used as the table of contents unchanged (for
            the nested sections the contents walker has to cope with).
        ncx: add the EPUB 2 navigation control file.
        nav: add the EPUB 3 navigation document.
        nav_in_spine: start the spine with the navigation document, as
            publishers that want the contents page readable do.
        **metadata: forwarded to :func:`epub_metadata_book`.
    """
    book = epub_metadata_book(**metadata)
    items = []
    for number, chapter in enumerate(chapters, 1):
        file_name = chapter.file_name or f"chapter{number}.xhtml"
        item = epub.EpubHtml(
            title=chapter.title, file_name=file_name, lang=chapter.lang
        )
        item.content = chapter.content
        book.add_item(item)
        items.append(item)

    if toc == "items":
        book.toc = list(items)
    elif toc == "links":
        book.toc = [
            epub.Link(
                item.file_name,
                chapter.toc_label or chapter.title,
                Path(item.file_name).stem,
            )
            for chapter, item in zip(chapters, items)
        ]
    elif toc is not None:
        book.toc = toc

    if ncx:
        book.add_item(epub.EpubNcx())
    if nav:
        book.add_item(epub.EpubNav())
    book.spine = (["nav"] if nav_in_spine else []) + items
    return book


def make_epub(path: Union[str, Path], **kwargs: Any) -> Path:
    """Write the book :func:`build_epub` describes to *path*."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epub.write_epub(str(path), build_epub(**kwargs))
    return path


def write_pdf(path: Union[str, Path], lines: Sequence[str]) -> Path:
    """Write a one page A4 PDF containing *lines*, one line per row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(path), pagesize=(8.27 * 72, 11.7 * 72))
    for offset, line in enumerate(lines):
        pdf.drawString(100, 700 - offset * 20, line)
    pdf.save()
    return path
