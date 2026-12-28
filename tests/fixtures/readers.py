"""Input document fixtures.

Every file is written under pytest's temporary directory, so a run started
from any working directory produces the same result and leaves no artefact
behind.
"""

from pathlib import Path

import pytest
from ebooklib import epub
from reportlab.pdfgen import canvas

from audify.readers.pdf import PdfReader


def _write_pdf(path: Path, lines: list[str]) -> Path:
    """Write a one page A4 PDF containing *lines*, one line per row."""
    pdf = canvas.Canvas(str(path), pagesize=(8.27 * 72, 11.7 * 72))
    for offset, line in enumerate(lines):
        pdf.drawString(100, 700 - offset * 20, line)
    pdf.save()
    return path


@pytest.fixture
def pdfs(tmp_path: Path) -> list[str]:
    """Two single page PDFs: one in English, one in Portuguese."""
    path_en = _write_pdf(tmp_path / "test_en.pdf", ["This is a test PDF content."])
    path_pt = _write_pdf(
        tmp_path / "test_pt.pdf", ["Este é um conteúdo de teste em PDF."]
    )
    return [str(path_en), str(path_pt)]


@pytest.fixture
def readers(pdfs: list[str]) -> list[PdfReader]:
    return [PdfReader(file_path) for file_path in pdfs]


@pytest.fixture(scope="session")
def test_pdf_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A multi sentence PDF for tests that need a real document on disk.

    The stem is "test" because callers assert on the derived title.
    """
    directory = tmp_path_factory.mktemp("documents")
    return _write_pdf(
        directory / "test.pdf",
        [
            "This is a test PDF content.",
            "Multiple sentences for testing.",
            "More test content here.",
        ],
    )


@pytest.fixture(scope="session")
def test_epub_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A one chapter EPUB titled "Test Book" in English."""
    book = epub.EpubBook()
    book.set_identifier("test123")
    book.set_title("Test Book")
    book.set_language("en")
    book.add_author("Test Author")

    chapter = epub.EpubHtml(title="Chapter 1", file_name="chapter1.xhtml", lang="en")
    chapter.content = """<html>
    <head><title>Chapter 1</title></head>
    <body>
    <h1>Chapter 1</h1>
    <p>This is test content for the EPUB file. It contains multiple sentences
    for testing purposes.</p>
    <p>More test content here to ensure proper text extraction.</p>
    </body>
    </html>"""

    book.add_item(chapter)
    book.toc = [chapter]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]

    epub_path = tmp_path_factory.mktemp("documents") / "test.epub"
    epub.write_epub(str(epub_path), book, {})
    return epub_path
