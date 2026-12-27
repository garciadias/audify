

from audify.utils.file_utils import PathManager


class TestPathManager:
    """Test cases for PathManager class methods."""

    def test_clean_file_name_basic_cleaning(self):
        """Test basic file_name cleaning operations."""
        file_name = "Test Book Title"

        result = PathManager.clean_file_name(file_name)

        assert result == "test_book_title"

    def test_clean_file_name_multiple_spaces(self):
        """Test cleaning file_name with multiple spaces."""
        file_name = "Test   Book    Title"

        result = PathManager.clean_file_name(file_name)

        assert result == "test_book_title"

    def test_clean_file_name_special_characters(self):
        """Test cleaning file_name with special characters."""
        file_name = "Test-Book@Title#2023!"

        result = PathManager.clean_file_name(file_name)

        assert result == "testbooktitle2023"

    def test_clean_file_name_accented_characters(self):
        """Test cleaning file_name with accented characters."""
        file_name = "Café Español Naïve"

        result = PathManager.clean_file_name(file_name)

        assert result == "cafe_espanol_naive"

    def test_clean_file_name_leading_trailing_underscores(self):
        """Test cleaning file_name with leading/trailing underscores."""
        file_name = "__Test Book__"

        result = PathManager.clean_file_name(file_name)

        assert result == "test_book"

    def test_clean_file_name_only_special_characters(self):
        """Test cleaning file_name with only special characters."""
        file_name = "!@#$%^&*()"

        result = PathManager.clean_file_name(file_name)

        assert result == ""

    def test_clean_file_name_numbers_and_letters(self):
        """Test cleaning file_name with numbers and letters."""
        file_name = "Book 123 Chapter 456"

        result = PathManager.clean_file_name(file_name)

        assert result == "book_123_chapter_456"

    def test_clean_file_name_all_accented_types(self):
        """Test cleaning file_name with all types of accented characters."""
        file_name = "àáâãäåèéêëìíîïòóôõöùúûüñç"

        result = PathManager.clean_file_name(file_name)

        assert result == "aaaaaaeeeeiiiiooooouuuunc"
