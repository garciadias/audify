import tempfile
from pathlib import Path
from unittest.mock import Mock, mock_open, patch

import bs4
import pytest
from ebooklib import ITEM_COVER, ITEM_DOCUMENT, ITEM_IMAGE
from ebooklib.epub import Link

from audify.readers.ebook import EpubReader


@pytest.fixture
def temp_epub_path():
    """Create a temporary EPUB file path."""
    with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as temp_file:
        temp_path = Path(temp_file.name)
    yield temp_path
    # Cleanup
    if temp_path.exists():
        temp_path.unlink()


@pytest.fixture
def mock_epub_book():
    """Create a mock EPUB book object."""
    mock_book = Mock()
    mock_book.title = "Test Book Title"
    mock_book.get_metadata.return_value = [("Test Metadata Title", {})]
    mock_book.spine = []  # Empty spine to fall back to all items
    mock_book.get_item_with_id = Mock(return_value=None)
    mock_book.toc = []  # Explicit empty TOC (Mock.toc returns a non-list Mock)
    return mock_book


@pytest.fixture
def mock_epub_items():
    """Create mock EPUB items (chapters, images, covers)."""
    # Mock document item (chapter)
    mock_chapter1 = Mock()
    mock_chapter1.id = "section1"
    mock_chapter1.get_type.return_value = ITEM_DOCUMENT
    mock_chapter1.get_name.return_value = "section1.xhtml"
    mock_chapter1.get_body_content.return_value = (
        b"<html><body><h1>Section 1</h1><p>"
        b"This is section 1 content. This is a longer paragraph to exceed 100 "
        b"characters. We need to ensure that the text length after extraction is "
        b"sufficient to pass the filter. Adding more text here to be safe."
        b"</p></body></html>"
    )

    mock_chapter2 = Mock()
    mock_chapter2.id = "section2"
    mock_chapter2.get_type.return_value = ITEM_DOCUMENT
    mock_chapter2.get_name.return_value = "section2.xhtml"
    mock_chapter2.get_body_content.return_value = (
        b"<html><body><h2>Section 2</h2><p>"
        b"This is section 2 content. This is a longer paragraph to exceed 100 "
        b"characters. We need to ensure that the text length after extraction is "
        b"sufficient to pass the filter. Adding more text here to be safe."
        b"</p></body></html>"
    )

    # Mock cover item
    mock_cover = Mock()
    mock_cover.id = "cover"
    mock_cover.get_type.return_value = ITEM_COVER
    mock_cover.get_name.return_value = "cover.jpg"
    mock_cover.content = b"fake_cover_image_data"

    # Mock image item
    mock_image = Mock()
    mock_image.id = "image1"
    mock_image.get_type.return_value = ITEM_IMAGE
    mock_image.get_name.return_value = "image1.png"
    mock_image.content = b"fake_image_data"

    return {
        "chapters": [mock_chapter1, mock_chapter2],
        "cover": mock_cover,
        "image": mock_image,
    }


class TestEpubReader:
    """Test suite for EpubReader class."""

    @patch("audify.readers.ebook.epub.read_epub")
    def test_init_success(self, mock_read_epub, temp_epub_path, mock_epub_book):
        """Test successful initialization of EpubReader."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)

        assert reader.path == temp_epub_path.resolve()
        assert reader.title == "Test Book Title"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_init_with_string_path(self, mock_read_epub, mock_epub_book):
        """Test initialization with string path."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader("test.epub")

        assert isinstance(reader.path, Path)
        assert reader.path == Path("test.epub").resolve()

    @patch("audify.readers.ebook.epub.read_epub")
    def test_read(self, mock_read_epub, temp_epub_path, mock_epub_book):
        """Test reading EPUB content."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        reader.read()

        assert reader.book == mock_epub_book
        mock_read_epub.assert_called_with(temp_epub_path)

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapters(
        self, mock_read_epub, temp_epub_path, mock_epub_book, mock_epub_items
    ):
        """Test getting chapters from EPUB."""
        mock_epub_book.get_items.return_value = mock_epub_items["chapters"] + [
            mock_epub_items["cover"]
        ]
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        reader.read()
        chapters = reader.get_chapters()

        assert len(chapters) == 2
        assert (
            chapters[0] == "<html><body><h1>Section 1</h1><p>"
            "This is section 1 content. This is a longer paragraph to exceed 100 "
            "characters. "
            "We need to ensure that the text length after extraction is sufficient "
            "to pass the filter. "
            "Adding more text here to be safe.</p></body></html>"
        )
        assert (
            chapters[1] == "<html><body><h2>Section 2</h2><p>"
            "This is section 2 content. This is a longer paragraph to exceed 100 "
            "characters. "
            "We need to ensure that the text length after extraction is sufficient "
            "to pass the filter. "
            "Adding more text here to be safe.</p></body></html>"
        )

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapters_no_documents(
        self, mock_read_epub, temp_epub_path, mock_epub_book, mock_epub_items
    ):
        """Test getting chapters when no document items exist."""
        mock_epub_book.get_items.return_value = [
            mock_epub_items["cover"],
            mock_epub_items["image"],
        ]
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        reader.read()
        chapters = reader.get_chapters()

        assert chapters == []

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapters_skips_multilingual_front_matter_by_filename(
        self,
        mock_read_epub,
        temp_epub_path,
        mock_epub_book,
        mock_epub_items,
    ):
        """Skip common non-chapter files like cubierta/titulo/notas."""
        mock_cubierta = Mock()
        mock_cubierta.get_type.return_value = ITEM_DOCUMENT
        mock_cubierta.get_name.return_value = "Text/cubierta.xhtml"
        mock_cubierta.get_body_content.return_value = (
            b"<html><body><p>" + b"x" * 300 + b"</p></body></html>"
        )

        mock_titulo = Mock()
        mock_titulo.get_type.return_value = ITEM_DOCUMENT
        mock_titulo.get_name.return_value = "Text/titulo.xhtml"
        mock_titulo.get_body_content.return_value = (
            b"<html><body><p>" + b"x" * 300 + b"</p></body></html>"
        )

        mock_notas = Mock()
        mock_notas.get_type.return_value = ITEM_DOCUMENT
        mock_notas.get_name.return_value = "Text/notas.xhtml"
        mock_notas.get_body_content.return_value = (
            b"<html><body><p>" + b"x" * 300 + b"</p></body></html>"
        )

        chapter_item = mock_epub_items["chapters"][0]

        mock_epub_book.spine = [
            ("c1", "yes"),
            ("c2", "yes"),
            ("c3", "yes"),
            ("c4", "yes"),
        ]

        id_map = {
            "c1": mock_cubierta,
            "c2": mock_titulo,
            "c3": chapter_item,
            "c4": mock_notas,
        }
        mock_epub_book.get_item_with_id.side_effect = lambda x: id_map.get(x)
        mock_epub_book.get_items.return_value = list(id_map.values())
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        chapters = reader.get_chapters()

        assert len(chapters) == 1
        assert "Section 1" in chapters[0]

    @patch("audify.readers.ebook.epub.read_epub")
    def test_extract_text(self, mock_read_epub, temp_epub_path, mock_epub_book):
        """Test extracting text from HTML chapter content."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><h1>Chapter Title</h1>"
            "<p>This is paragraph text.</p><div>More content</div></body></html>"
        )

        text = reader.extract_text(html_content)

        expected_text = "Chapter TitleThis is paragraph text.More content"
        assert text == expected_text

    @patch("audify.readers.ebook.epub.read_epub")
    def test_extract_text_empty_html(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test extracting text from empty HTML."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        text = reader.extract_text("<html><body></body></html>")

        assert text == ""

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_h1(self, mock_read_epub, temp_epub_path, mock_epub_book):
        """Test getting chapter title from h1 tag."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><h1>Chapter One</h1><p>Content here</p></body></html>"
        )

        title = reader.get_chapter_title(html_content)

        assert title == "Chapter One"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_h2(self, mock_read_epub, temp_epub_path, mock_epub_book):
        """Test getting chapter title from h2 tag."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><h2>Chapter Two</h2><p>Content here</p></body></html>"
        )

        title = reader.get_chapter_title(html_content)

        assert title == "Chapter Two"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_from_title_tag(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test getting chapter title from title tag."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><head><title>Page Title</title>"
            "</head><body><p>Content here</p></body></html>"
        )

        title = reader.get_chapter_title(html_content)

        assert title == "Page Title"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_from_header(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test getting chapter title from header tag."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><header>Header Title</header><p>Content here</p></body></html>"
        )

        title = reader.get_chapter_title(html_content)

        assert title == "Header Title"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_unknown(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test getting chapter title when no title elements found."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        # All paragraphs are long sentences ending with periods — no title found
        html_content = (
            "<html><body>"
            "<p>This is a long paragraph that ends with a period and "
            "clearly is not a title because it is too long and descriptive.</p>"
            "<p>Another paragraph with regular content that goes on and on.</p>"
            "</body></html>"
        )

        title = reader.get_chapter_title(html_content)

        assert title == "Unknown"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_from_class_attribute(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test extracting title from element with title-related CSS class."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            '<html><body><div class="chapter-title">The Dark Forest</div>'
            "<p>Content here</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "The Dark Forest"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_from_id_attribute(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test extracting title from element with title-related id."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            '<html><body><div id="chaptertitle">A New Beginning</div>'
            "<p>Content here</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "A New Beginning"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_from_calibre_heading(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test extracting title from Calibre-generated heading class."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            '<html><body><p class="calibre_heading">Midnight Sun</p>'
            "<p>The story begins...</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Midnight Sun"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_regex_chapter_number(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test extracting 'Chapter N' pattern from a paragraph."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><p>Chapter 3: The Journey Begins</p>"
            "<p>They set off at dawn.</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Chapter 3: The Journey Begins"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_regex_part(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test extracting 'Part N' pattern."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><p>Part II - The Return</p>"
            "<p>Content follows here.</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Part II - The Return"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_regex_prologue(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test extracting 'Prologue' pattern."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><p>Prologue</p>"
            "<p>A long time ago in a land far away...</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Prologue"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_regex_epilogue(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test extracting 'Epilogue' pattern."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><p>Epilogue: Aftermath</p><p>Years later...</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Epilogue: Aftermath"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_short_paragraph(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test extracting title from a short paragraph that looks like a title."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><p>The Great Escape</p>"
            "<p>It was a dark and stormy night when the prisoners made their move.</p>"
            "</body></html>"
        )
        assert reader.get_chapter_title(html_content) == "The Great Escape"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_emphasis_bold_chapter(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test extracting title from bold text with chapter pattern."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><p><strong>Chapter 7 — The Reckoning</strong></p>"
            "<p>The day had finally come.</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Chapter 7 — The Reckoning"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_heading_takes_priority(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that heading tags take priority over other strategies."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body>"
            "<h2>Real Title</h2>"
            '<p class="chapter-title">CSS Title</p>'
            "<p>Chapter 1: Paragraph Title</p>"
            "</body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Real Title"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_llm_fallback(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test LLM fallback when no other strategy works."""
        mock_read_epub.return_value = mock_epub_book

        mock_llm = Mock()
        mock_llm.generate.return_value = "The Forgotten Kingdom"

        reader = EpubReader(temp_epub_path, llm_config=mock_llm)
        # Long sentences with periods — no heading, no class, no pattern, no short title
        html_content = (
            "<html><body>"
            "<p>This is a fairly long first paragraph that clearly "
            "is not a title because it ends with a period.</p>"
            "<p>And this second paragraph is also regular content with a period.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "The Forgotten Kingdom"
        mock_llm.generate.assert_called_once()

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_llm_not_called_when_heading_found(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that LLM is not called when heading tag provides the title."""
        mock_read_epub.return_value = mock_epub_book

        mock_llm = Mock()
        reader = EpubReader(temp_epub_path, llm_config=mock_llm)
        html_content = "<html><body><h1>Found Title</h1><p>Content</p></body></html>"
        title = reader.get_chapter_title(html_content)
        assert title == "Found Title"
        mock_llm.generate.assert_not_called()

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_llm_error_returns_unknown(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that LLM errors fall back to Unknown."""
        mock_read_epub.return_value = mock_epub_book

        mock_llm = Mock()
        mock_llm.generate.side_effect = Exception("Connection refused")

        reader = EpubReader(temp_epub_path, llm_config=mock_llm)
        html_content = (
            "<html><body>"
            "<p>This is a fairly long first paragraph that clearly "
            "is not a title because it ends with a period.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "Unknown"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_llm_returns_unknown_string(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that LLM returning 'Unknown' is treated as no result."""
        mock_read_epub.return_value = mock_epub_book

        mock_llm = Mock()
        mock_llm.generate.return_value = "Unknown"

        reader = EpubReader(temp_epub_path, llm_config=mock_llm)
        html_content = (
            "<html><body>"
            "<p>This is a fairly long first paragraph that clearly "
            "is not a title because it ends with a period.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "Unknown"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_llm_reasoning_model(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that <think> tags from reasoning models are stripped."""
        mock_read_epub.return_value = mock_epub_book

        mock_llm = Mock()
        mock_llm.generate.return_value = (
            "<think>Let me analyze...</think>The Hidden Valley"
        )

        reader = EpubReader(temp_epub_path, llm_config=mock_llm)
        html_content = (
            "<html><body>"
            "<p>This is a fairly long first paragraph that clearly "
            "is not a title because it ends with a period.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "The Hidden Valley"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_no_llm_config_returns_unknown(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that without LLM config, unresolvable chapters return Unknown."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        assert reader.llm_config is None
        html_content = (
            "<html><body>"
            "<p>This is a fairly long first paragraph that clearly "
            "is not a title because it ends with a period.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "Unknown"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_roman_numeral_with_subtitle(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test Roman numeral pattern with subtitle."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><p>IV - The Last Stand</p><p>Content here.</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "IV - The Last Stand"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_title_from_book_title(self, mock_read_epub, temp_epub_path):
        """Test getting title from book.title attribute."""
        mock_book = Mock()
        mock_book.title = "Direct Book Title"
        mock_book.get_metadata.return_value = [("Metadata Title", {})]
        mock_read_epub.return_value = mock_book

        reader = EpubReader(temp_epub_path)

        assert reader.title == "Direct Book Title"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_title_from_metadata(self, mock_read_epub, temp_epub_path):
        """Test getting title from DC metadata when book.title is None."""
        mock_book = Mock()
        mock_book.title = None
        mock_book.get_metadata.return_value = [("Metadata Title", {})]
        mock_read_epub.return_value = mock_book

        reader = EpubReader(temp_epub_path)

        assert reader.title == "Metadata Title"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_title_missing(self, mock_read_epub, temp_epub_path):
        """Test getting title when both book.title and metadata are missing."""
        mock_book = Mock()
        mock_book.title = None
        mock_book.get_metadata.return_value = []
        mock_read_epub.return_value = mock_book

        reader = EpubReader(temp_epub_path)

        assert reader.title == "missing title"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_title_empty_metadata(self, mock_read_epub, temp_epub_path):
        """Test getting title when metadata exists but first element is empty."""
        mock_book = Mock()
        mock_book.title = None
        mock_book.get_metadata.return_value = [(None, {})]
        mock_read_epub.return_value = mock_book

        reader = EpubReader(temp_epub_path)

        assert reader.title == "missing title"

    @patch("builtins.open", new_callable=mock_open)
    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_cover_image_with_cover_item(
        self,
        mock_read_epub,
        mock_file_open,
        temp_epub_path,
        mock_epub_book,
        mock_epub_items,
    ):
        """Test getting cover image when ITEM_COVER exists."""
        mock_epub_book.get_items.return_value = [
            mock_epub_items["cover"],
            mock_epub_items["image"],
        ]
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        reader.read()

        with tempfile.TemporaryDirectory() as temp_dir:
            cover_path = reader.get_cover_image(temp_dir)

            assert cover_path == Path(f"{temp_dir}/cover.jpg")
            mock_file_open.assert_called_with(f"{temp_dir}/cover.jpg", "wb")
            mock_file_open().write.assert_called_with(b"fake_cover_image_data")

    @patch("builtins.open", new_callable=mock_open)
    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_cover_image_fallback_to_first_image(
        self,
        mock_read_epub,
        mock_file_open,
        temp_epub_path,
        mock_epub_book,
        mock_epub_items,
    ):
        """Test getting cover image when no ITEM_COVER, fallback to first ITEM_IMAGE."""
        mock_epub_book.get_items.return_value = [mock_epub_items["image"]]
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        reader.read()

        with tempfile.TemporaryDirectory() as temp_dir:
            cover_path = reader.get_cover_image(temp_dir)

            assert cover_path == Path(f"{temp_dir}/cover.jpg")
            mock_file_open.assert_called_with(f"{temp_dir}/cover.jpg", "wb")
            mock_file_open().write.assert_called_with(b"fake_image_data")

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_cover_image_no_images(
        self, mock_read_epub, temp_epub_path, mock_epub_book, mock_epub_items
    ):
        """Test getting cover image when no images exist."""
        mock_epub_book.get_items.return_value = mock_epub_items["chapters"]
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        reader.read()

        with tempfile.TemporaryDirectory() as temp_dir:
            cover_path = reader.get_cover_image(temp_dir)

            assert cover_path is None

    @patch("builtins.open", new_callable=mock_open)
    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_cover_image_with_path_object(
        self,
        mock_read_epub,
        mock_file_open,
        temp_epub_path,
        mock_epub_book,
        mock_epub_items,
    ):
        """Test getting cover image with Path object as output_path."""
        mock_epub_book.get_items.return_value = [mock_epub_items["cover"]]
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        reader.read()

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir)
            cover_path = reader.get_cover_image(output_path)

            assert cover_path == Path(f"{temp_dir}/cover.jpg")
            mock_file_open.assert_called_with(f"{temp_dir}/cover.jpg", "wb")

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_language(self, mock_read_epub, temp_epub_path, mock_epub_book):
        """Test getting language from metadata."""
        mock_epub_book.get_metadata.return_value = [("en", {})]
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        reader.read()
        language = reader.get_language()

        assert language == "en"
        mock_epub_book.get_metadata.assert_called_with("DC", "language")

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_language_multiple_languages(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test getting language when multiple languages in metadata."""
        mock_epub_book.get_metadata.return_value = [("en", {}), ("fr", {})]
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        reader.read()
        language = reader.get_language()

        assert language == "en"  # Should return first language

    @patch("audify.readers.ebook.epub.read_epub")
    def test_epub_read_exception(self, mock_read_epub, temp_epub_path):
        """Test handling of ebooklib exceptions during EPUB reading."""
        mock_read_epub.side_effect = Exception("Corrupted EPUB file")

        with pytest.raises(Exception, match="Corrupted EPUB file"):
            EpubReader(temp_epub_path)

    @patch("audify.readers.ebook.epub.read_epub")
    def test_bs4_parsing_malformed_html(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test BeautifulSoup handling of malformed HTML."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        malformed_html = "<html><body><h1>Unclosed tag<p>Missing closing tags"

        # BeautifulSoup should handle malformed HTML gracefully
        text = reader.extract_text(malformed_html)
        title = reader.get_chapter_title(malformed_html)

        assert "Unclosed tag" in text
        assert "Missing closing tags" in text
        assert "Unclosed tag" in title

    @patch("audify.readers.ebook.epub.read_epub")
    def test_path_resolution(self, mock_read_epub, mock_epub_book):
        """Test that paths are properly resolved to absolute paths."""
        mock_read_epub.return_value = mock_epub_book

        # Test with relative path
        relative_path = "relative/path/file.epub"
        reader = EpubReader(relative_path)

        # Verify path was resolved to absolute
        assert reader.path.is_absolute()
        assert reader.path == Path(relative_path).resolve()

    @patch("audify.readers.ebook.epub.read_epub")
    def test_file_write_exception_handling(
        self, mock_read_epub, temp_epub_path, mock_epub_book, mock_epub_items
    ):
        """Test handling of file write exceptions when saving cover image."""
        mock_epub_book.get_items.return_value = [mock_epub_items["cover"]]
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        reader.read()

        with patch("builtins.open", side_effect=IOError("Permission denied")):
            with tempfile.TemporaryDirectory() as temp_dir:
                with pytest.raises(IOError, match="Permission denied"):
                    reader.get_cover_image(temp_dir)

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_no_body_tag(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test title extraction from HTML without a <body> tag."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = "<p>Chapter 1: No Body Tag</p><p>Content here.</p>"

        title = reader.get_chapter_title(html_content)
        assert title == "Chapter 1: No Body Tag"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_empty_paragraphs_skipped(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that empty paragraphs are skipped during extraction."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body>"
            "<p></p><p>   </p>"
            "<p>Chapter 5: After Empty Paragraphs</p>"
            "<p>Some regular content follows here.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "Chapter 5: After Empty Paragraphs"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_emphasis_without_heading_or_class(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test bold emphasis tag extraction when no heading or class matches."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        # No headings, no title-related class/id, but bold text with chapter pattern
        html_content = (
            "<html><body>"
            "<p><b>Chapter 12 — The Awakening</b></p>"
            "<p>The sun rose over the mountains and everything changed.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "Chapter 12 — The Awakening"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_llm_with_empty_body(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test LLM fallback when body has no extractable text."""
        mock_read_epub.return_value = mock_epub_book

        mock_llm = Mock()
        reader = EpubReader(temp_epub_path, llm_config=mock_llm)
        # All paragraphs are empty — LLM should not be called
        html_content = "<html><body><p>   </p><p></p></body></html>"
        title = reader.get_chapter_title(html_content)
        assert title == "Unknown"
        mock_llm.generate.assert_not_called()

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_llm_strips_quotes(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that LLM response with quotes is properly stripped."""
        mock_read_epub.return_value = mock_epub_book

        mock_llm = Mock()
        mock_llm.generate.return_value = '"The Winding Road"'

        reader = EpubReader(temp_epub_path, llm_config=mock_llm)
        html_content = (
            "<html><body>"
            "<p>This is a fairly long first paragraph that clearly "
            "is not a title because it ends with a period.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "The Winding Road"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_llm_empty_response(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that empty LLM response falls back to Unknown."""
        mock_read_epub.return_value = mock_epub_book

        mock_llm = Mock()
        mock_llm.generate.return_value = ""

        reader = EpubReader(temp_epub_path, llm_config=mock_llm)
        html_content = (
            "<html><body>"
            "<p>This is a fairly long first paragraph that clearly "
            "is not a title because it ends with a period.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "Unknown"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_class_with_empty_text(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that title-class elements with empty text are skipped."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body>"
            '<div class="chapter-title">   </div>'
            "<p>Actual Title Here</p>"
            "<p>Then some long content that follows after the title paragraph.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "Actual Title Here"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapter_title_heading_empty_text_falls_through(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test that heading tags with empty text fall through to next strategy."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body><h1>   </h1><p>Prologue: The Beginning</p></body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "Prologue: The Beginning"

    # --- Regression tests for review findings ---

    @patch("audify.readers.ebook.epub.read_epub")
    def test_heading_body_h1_preferred_over_head_title(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Regression: <h1> in body should win over <title> in <head>."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><head><title>Page Title</title></head>"
            "<body><h1>Body Heading</h1><p>Content.</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Body Heading"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_heading_title_fallback_when_no_body_heading(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Regression: <title> should still work when no heading in body."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><head><title>Fallback Title</title></head>"
            "<body><p>Content only, no headings here.</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Fallback Title"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_title_attr_no_false_positive_on_section_content(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Regression: class='section-content' should NOT match title pattern."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        # The div has a non-title class; the content is long enough
        # and ends with a period to avoid matching short-paragraph heuristic
        html_content = (
            "<html><body>"
            '<div class="section-content">'
            "This is a long paragraph inside a section-content div "
            "that should not be matched as a title at all.</div>"
            "<p>Another long paragraph to fill the body "
            "with regular text content.</p>"
            "</body></html>"
        )
        # Should NOT match "section-content" as a title class
        title = reader.get_chapter_title(html_content)
        assert title == "Unknown"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_title_attr_true_positive_still_matches(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Regression: class='chapter-title' should still match."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body>"
            '<div class="chapter-title">The Real Title</div>'
            "<p>Content.</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "The Real Title"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_nested_wrapper_returns_leaf_not_container(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Regression: nested <div> wrapper should not return combined text."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        # Use a non-title class so strategy 2 doesn't match the wrapper
        html_content = (
            "<html><body>"
            '<div class="content"><p>Chapter 3</p>'
            "<p>Body text that is long enough to not look like a "
            "title and ends with a period.</p></div>"
            "</body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Chapter 3"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_title_attr_matches_token_at_start(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Regression: class starting with a title token should match."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body>"
            '<p class="title-text">Opening Title</p>'
            "<p>Content.</p></body></html>"
        )
        assert reader.get_chapter_title(html_content) == "Opening Title"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_title_attr_no_false_positive_on_subtitle(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Regression: class='subtitle' should NOT match (embedded 'title')."""
        mock_read_epub.return_value = mock_epub_book

        reader = EpubReader(temp_epub_path)
        html_content = (
            "<html><body>"
            '<div class="subtitle">'
            "This is a long subtitle paragraph that should not "
            "be matched as a title by the CSS class pattern.</div>"
            "<p>Another long paragraph with regular content "
            "that fills the body.</p>"
            "</body></html>"
        )
        title = reader.get_chapter_title(html_content)
        assert title == "Unknown"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_extract_from_title_attributes_with_non_tag(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test _extract_from_title_attributes handles non-Tag elements."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        soup = bs4.BeautifulSoup("<html><body>Text</body></html>", "html.parser")
        # Mock find_all to return a non-Tag
        non_tag = bs4.element.NavigableString("test")
        with patch.object(soup, "find_all") as mock_find_all:
            mock_find_all.return_value = [non_tag]
            result = reader._extract_from_title_attributes(soup)
            assert result == ""

    @patch("audify.readers.ebook.epub.read_epub")
    def test_extract_from_emphasis_tags_with_non_tag(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test _extract_from_emphasis_tags handles non-Tag children."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        # Soup where body has a NavigableString child (text node)
        soup = bs4.BeautifulSoup("<html><body>Text</body></html>", "html.parser")
        result = reader._extract_from_emphasis_tags(soup)
        assert result == ""

    @patch("audify.readers.ebook.epub.read_epub")
    def test_is_leaf_paragraph_with_non_tag(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test _is_leaf_paragraph returns True for non-Tag."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        non_tag = bs4.element.NavigableString("test")
        result = reader._is_leaf_paragraph(non_tag)
        assert result is True

    @patch("audify.readers.ebook.epub.read_epub")
    def test_extract_short_paragraph_title_with_nested_paragraph(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Test _extract_short_paragraph_title skips nested paragraphs."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        # Create a div containing a p element with long text ending with period
        soup = bs4.BeautifulSoup(
            "<html><body><div><p>This is a long paragraph that definitely exceeds "
            "eighty characters and ends with a period.</p></div></body></html>",
            "html.parser",
        )
        result = reader._extract_short_paragraph_title(soup)
        # Should skip the div (nested) and the p is too long
        assert result == ""


class TestEpubReaderTocGrouping:
    """TOC-based chapter grouping unit tests."""

    # ------------------------------------------------------------------
    # _flatten_toc_hrefs
    # ------------------------------------------------------------------

    @patch("audify.readers.ebook.epub.read_epub")
    def test_flatten_toc_hrefs_empty(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Empty TOC list yields empty href list."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        reader.book.toc = []
        assert reader._flatten_toc_hrefs() == []

    @patch("audify.readers.ebook.epub.read_epub")
    def test_flatten_toc_hrefs_flat(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Flat TOC of Link objects yields matching hrefs in order."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        reader.book.toc = [
            Link("Text/ch1.xhtml", "Ch 1"),
            Link("Text/ch2.xhtml", "Ch 2"),
            Link("Text/ch3.xhtml", "Ch 3"),
        ]
        assert reader._flatten_toc_hrefs() == [
            "Text/ch1.xhtml",
            "Text/ch2.xhtml",
            "Text/ch3.xhtml",
        ]

    @patch("audify.readers.ebook.epub.read_epub")
    def test_flatten_toc_hrefs_nested(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Nested (Link, [Link]) tuples are flattened into a single list."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        reader.book.toc = [
            (
                Link("Text/part1.xhtml", "Part 1"),
                [
                    Link("Text/ch1.xhtml", "Ch 1"),
                    Link("Text/ch2.xhtml", "Ch 2"),
                ],
            ),
            Link("Text/ch3.xhtml", "Ch 3"),
        ]
        assert reader._flatten_toc_hrefs() == [
            "Text/part1.xhtml",
            "Text/ch1.xhtml",
            "Text/ch2.xhtml",
            "Text/ch3.xhtml",
        ]

    @patch("audify.readers.ebook.epub.read_epub")
    def test_flatten_toc_hrefs_fragment(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """href values with URI fragments are returned as-is (stripped later)."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        reader.book.toc = [Link("Text/ch1.xhtml#section1", "Ch 1")]
        assert reader._flatten_toc_hrefs() == ["Text/ch1.xhtml#section1"]

    @patch("audify.readers.ebook.epub.read_epub")
    def test_flatten_toc_hrefs_non_list(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """TOC attribute that is not a list returns empty list."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        reader.book.toc = None
        assert reader._flatten_toc_hrefs() == []

    # ------------------------------------------------------------------
    # _build_toc_item_name_set
    # ------------------------------------------------------------------

    @patch("audify.readers.ebook.epub.read_epub")
    def test_build_toc_item_name_set(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """TOC hrefs are normalized: fragment stripped, leading ./ and /
        removed, lowercased."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        reader.book.toc = [
            Link("Text/Chapter1.xhtml", "Ch 1"),
            Link("./Text/Chapter2.xhtml#frag", "Ch 2"),
            Link("/Text/Chapter3.xhtml", "Ch 3"),
            Link("Text/Chapter4.xhtml", "Ch 4"),
        ]
        result = reader._build_toc_item_name_set()
        assert result == {
            "text/chapter1.xhtml",
            "text/chapter2.xhtml",
            "text/chapter3.xhtml",
            "text/chapter4.xhtml",
        }

    # ------------------------------------------------------------------
    # _merge_items
    # ------------------------------------------------------------------

    @patch("audify.readers.ebook.epub.read_epub")
    def test_merge_items_empty(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Empty items list returns None."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        assert reader._merge_items([]) is None

    @patch("audify.readers.ebook.epub.read_epub")
    def test_merge_items_single(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Single item returns its decoded body content directly."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        item = Mock()
        item.get_body_content.return_value = b"<html><body>Hello</body></html>"
        item.get_name.return_value = "ch1.xhtml"
        assert reader._merge_items([item]) == "<html><body>Hello</body></html>"

    @patch("audify.readers.ebook.epub.read_epub")
    def test_merge_items_multiple(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Multiple items are merged into a single combined HTML document."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        item1 = Mock()
        item1.get_body_content.return_value = (
            b"<html><body><p>First item</p></body></html>"
        )
        item1.get_name.return_value = "ch1.xhtml"
        item2 = Mock()
        item2.get_body_content.return_value = (
            b"<html><body><p>Second item</p></body></html>"
        )
        item2.get_name.return_value = "ch2.xhtml"
        result = reader._merge_items([item1, item2])
        assert result is not None
        assert "<p>First item</p>" in result
        assert "<p>Second item</p>" in result
        assert result.startswith("<html><body>")

    @patch("audify.readers.ebook.epub.read_epub")
    def test_merge_items_decode_failure(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Item with undecodable body is skipped in a multi-item merge."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        bad_item = Mock()
        bad_item.get_body_content.side_effect = Exception("decode error")
        bad_item.get_name.return_value = "bad.xhtml"
        good_item = Mock()
        good_item.get_body_content.return_value = b"<html><body>Good</body></html>"
        good_item.get_name.return_value = "good.xhtml"
        result = reader._merge_items([bad_item, good_item])
        assert result is not None
        assert "Good" in result

    @patch("audify.readers.ebook.epub.read_epub")
    def test_merge_items_no_body_tag(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Item without <body> tag falls back to decode_contents on soup."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        item = Mock()
        # Content has no <body> tag -> soup.find("body") is None
        item.get_body_content.return_value = b"<div>No body here</div>"
        item.get_name.return_value = "nobody.xhtml"
        result = reader._merge_items([item])
        assert result is not None
        assert "No body here" in result

    # ------------------------------------------------------------------
    # _looks_like_toc (classmethod)
    # ------------------------------------------------------------------

    @patch("audify.readers.ebook.epub.read_epub")
    def test_looks_like_toc_true(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Content with many links and multiple TOC indicators is classified as TOC."""
        mock_read_epub.return_value = mock_epub_book
        html = (
            "<html><body>"
            "<h1>Table of Contents</h1>"
            "<ul>"
            "<li><a href='#c1'>Chapter 1</a></li>"
            "<li><a href='#c2'>Chapter 2</a></li>"
            "<li><a href='#c3'>Chapter 3</a></li>"
            "<li><a href='#c4'>Chapter 4</a></li>"
            "<li><a href='#c5'>Chapter 5</a></li>"
            "<li><a href='#c6'>Chapter 6</a></li>"
            "</ul>"
            "</body></html>"
        )
        soup = bs4.BeautifulSoup(html, "html.parser")
        # _is_valid_chapter lowercases the text before calling _looks_like_toc
        text = soup.get_text(separator=" ", strip=True).lower()
        assert EpubReader._looks_like_toc(soup, text) is True

    @patch("audify.readers.ebook.epub.read_epub")
    def test_looks_like_toc_false(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Normal chapter prose is not classified as TOC."""
        mock_read_epub.return_value = mock_epub_book
        html = (
            "<html><body>"
            "<p>The quick brown fox jumps over the lazy dog. "
            "This is a normal paragraph with no table of contents indicators. "
            "It goes on and on about nothing in particular.</p>"
            "</body></html>"
        )
        soup = bs4.BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator=" ", strip=True)
        assert EpubReader._looks_like_toc(soup, text) is False

    @patch("audify.readers.ebook.epub.read_epub")
    def test_looks_like_toc_h4_heading(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """TOC with an h4 heading and many cross-doc links is detected."""
        mock_read_epub.return_value = mock_epub_book
        html = (
            "<html><body>"
            "<h4>Contents</h4>"
            "<ul>"
            "<li><a href='c1.xhtml'>Chapter 1</a></li>"
            "<li><a href='c2.xhtml'>Chapter 2</a></li>"
            "<li><a href='c3.xhtml'>Chapter 3</a></li>"
            "<li><a href='c4.xhtml'>Chapter 4</a></li>"
            "<li><a href='c5.xhtml'>Chapter 5</a></li>"
            "<li><a href='c6.xhtml'>Chapter 6</a></li>"
            "</ul>"
            "</body></html>"
        )
        soup = bs4.BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator=" ", strip=True).lower()
        assert EpubReader._looks_like_toc(soup, text) is True

    @patch("audify.readers.ebook.epub.read_epub")
    def test_looks_like_toc_css_class(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """TOC identified by epub:type with cross-doc links."""
        mock_read_epub.return_value = mock_epub_book
        html = (
            "<html><body epub:type='toc'>"
            "<ul>"
            "<li><a href='c1.xhtml'>Chapter 1</a></li>"
            "<li><a href='c2.xhtml'>Chapter 2</a></li>"
            "<li><a href='c3.xhtml'>Chapter 3</a></li>"
            "<li><a href='c4.xhtml'>Chapter 4</a></li>"
            "<li><a href='c5.xhtml'>Chapter 5</a></li>"
            "</ul>"
            "</div>"
            "</body></html>"
        )
        soup = bs4.BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator=" ", strip=True).lower()
        assert EpubReader._looks_like_toc(soup, text) is True

    @patch("audify.readers.ebook.epub.read_epub")
    def test_looks_like_toc_link_heavy_chapter_not_toc(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """A chapter with many links but substantial text is NOT classified as TOC."""
        mock_read_epub.return_value = mock_epub_book
        links = "".join(f"<li><a href='#r{i}'>Ref {i}</a></li>" for i in range(30))
        body_text = (
            "This is a substantial chapter about the history of modern philosophy. "
            * 50
        )
        html = (
            "<html><body>"
            f"<h1>Chapter 12: References</h1>"
            f"<p>{body_text}</p>"
            f"<ul>{links}</ul>"
            "</body></html>"
        )
        soup = bs4.BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator=" ", strip=True).lower()
        assert EpubReader._looks_like_toc(soup, text) is False

    @patch("audify.readers.ebook.epub.read_epub")
    def test_looks_like_toc_high_link_density(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Content with epub:type=toc but no heading is TOC."""
        mock_read_epub.return_value = mock_epub_book
        links = "".join(f"<li><a href='c{i}.xhtml'>Item {i}</a></li>" for i in range(6))
        html = (
            "<html><body epub:type='toc'>"
            f"<ul>{links}</ul>"
            "</body></html>"
        )
        soup = bs4.BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator=" ", strip=True).lower()
        assert EpubReader._looks_like_toc(soup, text) is True

    # ------------------------------------------------------------------
    # _looks_like_copyright (static)
    # ------------------------------------------------------------------

    @patch("audify.readers.ebook.epub.read_epub")
    def test_looks_like_copyright_true(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Text with 3+ copyright indicators returns True."""
        mock_read_epub.return_value = mock_epub_book
        # _is_valid_chapter lowercases before calling _looks_like_copyright
        text = (
            "copyright \u00a9 2024 example publishing. "
            "all rights reserved. isbn 978-1-234-56789-0."
        )
        assert EpubReader._looks_like_copyright(text) is True

    @patch("audify.readers.ebook.epub.read_epub")
    def test_looks_like_copyright_false(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Regular prose without enough indicators returns False."""
        mock_read_epub.return_value = mock_epub_book
        text = (
            "This is a regular paragraph without any copyright information. "
            "It contains only normal narrative text."
        )
        assert EpubReader._looks_like_copyright(text) is False

    # ------------------------------------------------------------------
    # _is_valid_chapter
    # ------------------------------------------------------------------

    @patch("audify.readers.ebook.epub.read_epub")
    def test_is_valid_chapter_too_short_bytes(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """HTML shorter than 100 bytes is rejected."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        assert reader._is_valid_chapter("<html><body></body></html>") is False

    @patch("audify.readers.ebook.epub.read_epub")
    def test_is_valid_chapter_too_short_visible(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """HTML with fewer than 80 visible characters is rejected."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        html = "<html><body><p>Short text.</p></body></html>"
        assert reader._is_valid_chapter(html) is False

    @patch("audify.readers.ebook.epub.read_epub")
    def test_is_valid_chapter_valid(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Chapter with enough content passes all validation checks."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        html = "<html><body><p>" + ("A" * 200) + "</p></body></html>"
        assert reader._is_valid_chapter(html) is True

    # ------------------------------------------------------------------
    # _get_chapters_grouped_by_toc
    # ------------------------------------------------------------------

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapters_grouped_by_toc_empty_toc(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Empty TOC yields empty chapter list (falls through to legacy)."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)
        reader.book.toc = []
        assert reader._get_chapters_grouped_by_toc() == []

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapters_grouped_by_toc_insufficient_matches(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Too few TOC-to-spine matches triggers fallback (empty list)."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)

        reader.book.toc = [
            Link("Text/ch1.xhtml", "Ch 1"),
            Link("Text/ch2.xhtml", "Ch 2"),
            Link("Text/ch3.xhtml", "Ch 3"),
            Link("Text/ch4.xhtml", "Ch 4"),
        ]

        ch1 = Mock()
        ch1.get_name.return_value = "Text/ch1.xhtml"
        ch1.get_type.return_value = ITEM_DOCUMENT
        ch1.get_body_content.return_value = (
            b"<html><body><p>" + b"Valid content " * 20 + b"</p></body></html>"
        )
        ch2 = Mock()
        ch2.get_name.return_value = "Text/ch2.xhtml"
        ch2.get_type.return_value = ITEM_DOCUMENT
        ch2.get_body_content.return_value = (
            b"<html><body><p>" + b"Valid content " * 20 + b"</p></body></html>"
        )

        reader.book.spine = [("ch1_id", "yes"), ("ch2_id", "yes")]
        reader.book.get_item_with_id.side_effect = lambda sid: {
            "ch1_id": ch1,
            "ch2_id": ch2,
        }.get(sid)

        assert reader._get_chapters_grouped_by_toc() == []

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapters_grouped_by_toc_single_chapter_blob_check(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """1 chapter from many TOC entries triggers fallback (single-blob guard)."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)

        reader.book.toc = [
            Link("Text/ch1.xhtml", "Ch 1"),
            Link("Text/ch2.xhtml", "Ch 2"),
            Link("Text/ch3.xhtml", "Ch 3"),
        ]

        ch1 = Mock()
        ch1.get_name.return_value = "Text/ch1.xhtml"
        ch1.get_type.return_value = ITEM_DOCUMENT
        ch1.get_body_content.return_value = (
            b"<html><body><p>" + b"Valid content " * 20 + b"</p></body></html>"
        )
        sub1 = Mock()
        sub1.get_name.return_value = "Text/sub1.xhtml"
        sub1.get_type.return_value = ITEM_DOCUMENT
        sub1.get_body_content.return_value = (
            b"<html><body><p>" + b"More valid content " * 20 + b"</p></body></html>"
        )

        reader.book.spine = [("ch1_id", "yes"), ("sub1_id", "yes")]
        reader.book.get_item_with_id.side_effect = lambda sid: {
            "ch1_id": ch1,
            "sub1_id": sub1,
        }.get(sid)

        chapters = reader._get_chapters_grouped_by_toc()
        assert chapters == []

    @patch("audify.readers.ebook.epub.read_epub")
    def test_get_chapters_grouped_by_toc_success(
        self, mock_read_epub, temp_epub_path, mock_epub_book
    ):
        """Spine items are correctly grouped by TOC boundaries with 4+ entries."""
        mock_read_epub.return_value = mock_epub_book
        reader = EpubReader(temp_epub_path)

        reader.book.toc = [
            Link("Text/ch1.xhtml", "Ch 1"),
            Link("Text/ch2.xhtml", "Ch 2"),
            Link("Text/ch3.xhtml", "Ch 3"),
            Link("Text/ch4.xhtml", "Ch 4"),
        ]

        body = b"<html><body><p>" + b"Valid content. " * 20 + b"</p></body></html>"

        ch1 = Mock()
        ch1.get_name.return_value = "Text/ch1.xhtml"
        ch1.get_type.return_value = ITEM_DOCUMENT
        ch1.get_body_content.return_value = body

        ch2 = Mock()
        ch2.get_name.return_value = "Text/ch2.xhtml"
        ch2.get_type.return_value = ITEM_DOCUMENT
        ch2.get_body_content.return_value = body

        ch3 = Mock()
        ch3.get_name.return_value = "Text/ch3.xhtml"
        ch3.get_type.return_value = ITEM_DOCUMENT
        ch3.get_body_content.return_value = body

        ch4 = Mock()
        ch4.get_name.return_value = "Text/ch4.xhtml"
        ch4.get_type.return_value = ITEM_DOCUMENT
        ch4.get_body_content.return_value = body

        reader.book.spine = [
            ("ch1_id", "yes"),
            ("ch2_id", "yes"),
            ("ch3_id", "yes"),
            ("ch4_id", "yes"),
        ]

        def _get_item(spine_id):
            mapping = {
                "ch1_id": ch1,
                "ch2_id": ch2,
                "ch3_id": ch3,
                "ch4_id": ch4,
            }
            return mapping.get(spine_id)

        reader.book.get_item_with_id.side_effect = _get_item

        chapters = reader._get_chapters_grouped_by_toc()
        assert len(chapters) == 4
        assert all("Valid content" in ch for ch in chapters)


class TestCalibreIndexSplitNames:
    """Calibre names every spine item index_split_NNN.html.

    The other names come from a survey of 271 EPUBs (10,066 documents): each
    is back matter that the substring rule skips, including joined names that
    a whole-word rule would miss. Names are lowercased, as the callers pass
    them.
    """

    @pytest.mark.parametrize(
        "item_name",
        ["index_split_000.html", "text/index_split_012.xhtml", "chapter_01.xhtml"],
    )
    def test_calibre_split_files_and_chapters_are_kept(self, item_name):
        assert EpubReader._should_skip_document_by_name(item_name) is False

    @pytest.mark.parametrize(
        "item_name",
        [
            # single tokens
            "notes.html",
            "toc.xhtml",
            "cover.xhtml",
            "index.html",
            # back matter named with a separator
            "oebps/text/appendix-a.xhtml",
            "ops/xhtml/chapter1_notes.xhtml",
            "oebps/xhtml/notes-ch3.xhtml",
            "oebps/xhtml/mini_toc.xhtml",
            "oebps/author_bios.html",
            # joined names that only substring matching catches
            "oebps/navigation.xhtml",
            "oebps/xhtml/appendixa.html",
            "oebps/text/coverpage.xhtml",
            "e9781/xhtml/authorbio.xhtml",
            "oebps/endnotes.xhtml",
            "oebps/discover-page.xhtml",
            # a folder name counts too
            "oebps/notes/01.xhtml",
        ],
    )
    def test_back_matter_is_skipped(self, item_name):
        assert EpubReader._should_skip_document_by_name(item_name) is True

    def test_only_calibre_split_names_are_exempt(self):
        # A real index that is not a Calibre split file is still skipped.
        assert EpubReader._should_skip_document_by_name("index_terms.html") is True
        assert EpubReader._should_skip_document_by_name("index_split.html") is True


class TestTocChapterTitles:
    """The table of contents names a chapter better than its first heading.

    Real books put the number and the title in separate elements, so the
    first heading is often just "1" or "CHAPTER 1", while the TOC says
    "Chapter 1: A Grin Without a Cat".
    """

    BODY = "<p>" + "Plenty of chapter text to pass the validity check. " * 5 + "</p>"

    def _epub(self, tmp_path, chapters):
        from ebooklib import epub

        book = epub.EpubBook()
        book.set_identifier("urn:uuid:toc-titles")
        book.set_title("TOC Titles")
        book.set_language("en")
        items, links = [], []
        for i, (heading_html, toc_label) in enumerate(chapters, 1):
            item = epub.EpubHtml(title=f"c{i}", file_name=f"c{i}.xhtml", lang="en")
            item.content = f"<html><body>{heading_html}{self.BODY}</body></html>"
            book.add_item(item)
            items.append(item)
            links.append(epub.Link(f"c{i}.xhtml", toc_label, f"c{i}"))
        book.toc = links
        book.spine = items
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        path = tmp_path / "toc.epub"
        epub.write_epub(str(path), book)
        return EpubReader(path)

    def test_toc_label_names_a_numbered_chapter(self, tmp_path):
        reader = self._epub(
            tmp_path,
            [
                (
                    '<p class="h2a">1</p><p class="h2b">Electric Dreams</p>',
                    "1 Electric Dreams",
                ),
                ("<h2>CHAPTER 2</h2><h2>The Trouble</h2>", "Chapter 2: The Trouble"),
                ('<p class="hd">C HAPTER T HREE</p>', "Chapter Three: Standards"),
            ],
        )
        titles = [reader.get_chapter_title(c) for c in reader.get_chapters()]
        assert titles == [
            "1 Electric Dreams",
            "Chapter 2: The Trouble",
            "Chapter Three: Standards",
        ]

    def test_bare_toc_label_falls_back_to_the_heading(self, tmp_path):
        reader = self._epub(
            tmp_path,
            [
                ("<h1>Priming</h1>", "1"),
                ("<h1>Confabulation</h1>", "Chapter 2"),
                ("<h1>Confirmation Bias</h1>", "III"),
            ],
        )
        titles = [reader.get_chapter_title(c) for c in reader.get_chapters()]
        assert titles == ["Priming", "Confabulation", "Confirmation Bias"]

    def test_html_not_from_the_reader_uses_the_heading(self, tmp_path):
        reader = self._epub(
            tmp_path,
            [("<h1>A</h1>", "One"), ("<h1>B</h1>", "Two"), ("<h1>C</h1>", "Three")],
        )
        loose = "<h1>Loose Heading</h1><p>x</p>"
        assert reader.get_chapter_title(loose) == "Loose Heading"

    def test_bare_heading_is_joined_with_the_next_heading(self, tmp_path):
        reader = self._epub(
            tmp_path,
            [
                ("<h1>CHAPTER FOUR</h1><h1>April 2022</h1>", "Chapter Four"),
                ("<h2>2</h2><h2>The Techlash</h2>", "2"),
                ("<h1>Prologue</h1><h2>Morning</h2>", "3"),
            ],
        )
        titles = [reader.get_chapter_title(c) for c in reader.get_chapters()]
        assert titles == ["CHAPTER FOUR: April 2022", "2: The Techlash", "Prologue"]

    def test_toc_casing_wins_when_both_only_number_the_chapter(self, tmp_path):
        reader = self._epub(
            tmp_path,
            [
                ("<h1>CHAPTER FOUR</h1><p>No title here.</p>", "Chapter Four"),
                ("<p>No heading at all.</p>", "Chapter Five"),
                ("<h1>Real</h1>", "6"),
            ],
        )
        titles = [reader.get_chapter_title(c) for c in reader.get_chapters()]
        assert titles == ["Chapter Four", "Chapter Five", "Real"]

    def test_identical_bodies_keep_their_own_toc_labels(self, tmp_path):
        reader = self._epub(
            tmp_path,
            [
                ("<h1>Notes</h1>", "Notes to Part One"),
                ("<h1>Notes</h1>", "Notes to Part Two"),
                ("<h1>Other</h1>", "Other"),
            ],
        )
        titles = [reader.get_chapter_title(c) for c in reader.get_chapters()]
        assert titles == ["Notes to Part One", "Notes to Part Two", "Other"]

    def test_a_later_section_heading_is_not_the_subtitle(self, tmp_path):
        prose = "<p>" + "Chapter prose. " * 10 + "</p>"
        reader = self._epub(
            tmp_path,
            [
                (f"<h1>CHAPTER 1</h1>{prose}<h2>Exercises</h2>", "1"),
                ("<h1>CHAPTER 2</h1><!-- x --><h2>The Title</h2>", "2"),
                ("<h1>Coda</h1>", "3"),
            ],
        )
        titles = [reader.get_chapter_title(c) for c in reader.get_chapters()]
        # "1" (the TOC's bare number beats the bare heading), not
        # "CHAPTER 1: Exercises"
        assert titles == ["1", "CHAPTER 2: The Title", "Coda"]


@pytest.mark.parametrize(
    ("title", "bare"),
    [
        ("Chapter Twenty-One", True),
        ("Twenty One", True),
        ("thirty", True),
        ("Twenty-One Days", False),
        ("IV", True),
        ("Chapter XIV", True),
        ("MCMXC", True),
        ("Civil", False),
        ("Vivid", False),
        ("Mild", False),
        ("C HAPTER T HREE", True),
        ("The Turning Point", False),
    ],
)
def test_bare_number_titles(title, bare):
    from audify.readers.ebook import _is_bare_number_title

    assert _is_bare_number_title(title) is bare
