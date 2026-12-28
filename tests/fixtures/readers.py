"""Input document fixtures.

Every file is written under pytest's temporary directory, so a run started
from any working directory produces the same result and leaves no artefact
behind.
"""

from pathlib import Path

import pytest

from audify.readers.pdf import PdfReader
from tests.fixtures.books import Chapter, make_epub, write_pdf


@pytest.fixture
def pdfs(tmp_path: Path) -> list[str]:
    """Two single page PDFs: one in English, one in Portuguese."""
    path_en = write_pdf(tmp_path / "test_en.pdf", ["This is a test PDF content."])
    path_pt = write_pdf(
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
    return write_pdf(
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
    return make_epub(
        tmp_path_factory.mktemp("documents") / "test.epub",
        identifier="test123",
        title="Test Book",
        language="en",
        authors=["Test Author"],
        chapters=[
            Chapter(
                title="Chapter 1",
                content="""<html>
    <head><title>Chapter 1</title></head>
    <body>
    <h1>Chapter 1</h1>
    <p>This is test content for the EPUB file. It contains multiple sentences
    for testing purposes.</p>
    <p>More test content here to ensure proper text extraction.</p>
    </body>
    </html>""",
            )
        ],
        nav_in_spine=True,
    )
