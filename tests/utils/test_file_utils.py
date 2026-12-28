import unicodedata
from pathlib import Path
from unittest.mock import patch

import pytest

from audify.utils.file_utils import MAX_FILESYSTEM_NAME_BYTES, PathManager


class TestPathManager:
    """Test cases for PathManager class methods."""

    def test_ensure_directory_exists_new_directory(self, tmp_path):
        """Test creating a new directory."""
        new_dir = tmp_path / "new_directory"

        result = PathManager.ensure_directory_exists(new_dir)

        assert new_dir.exists()
        assert result == new_dir

    def test_ensure_directory_exists_existing_directory(self, tmp_path):
        """Test with an already existing directory."""
        existing_dir = tmp_path / "existing"
        existing_dir.mkdir()

        result = PathManager.ensure_directory_exists(existing_dir)

        assert existing_dir.exists()
        assert result == existing_dir

    def test_ensure_directory_exists_without_parents(self, tmp_path):
        """Test creating directory without creating parents."""
        new_dir = tmp_path / "parent" / "child"

        with pytest.raises(FileNotFoundError):
            PathManager.ensure_directory_exists(new_dir, create_parents=False)

    def test_ensure_directory_exists_with_parents(self, tmp_path):
        """Test creating directory with parent directories."""
        new_dir = tmp_path / "parent" / "child"

        result = PathManager.ensure_directory_exists(new_dir, create_parents=True)

        assert new_dir.exists()
        assert result == new_dir

    def test_ensure_directory_exists_permission_error(self, tmp_path):
        """Test handling permission errors during directory creation."""
        new_dir = tmp_path / "restricted"

        with patch.object(Path, "mkdir") as mock_mkdir:
            mock_mkdir.side_effect = OSError("Permission denied")

            with pytest.raises(OSError, match="Permission denied"):
                PathManager.ensure_directory_exists(new_dir)

    def test_validate_file_exists_valid_file(self, tmp_path):
        """Test validating an existing file."""
        test_file = tmp_path / "test.txt"
        test_file.touch()

        result = PathManager.validate_file_exists(test_file)

        assert result == test_file

    def test_validate_file_exists_missing_file(self, tmp_path):
        """Test validating a missing file."""
        missing_file = tmp_path / "missing.txt"

        with pytest.raises(FileNotFoundError, match="File not found"):
            PathManager.validate_file_exists(missing_file)

    def test_create_temp_directory_default_prefix(self):
        """Test creating temporary directory with default prefix."""
        with patch("tempfile.mkdtemp") as mock_mkdtemp:
            mock_mkdtemp.return_value = "/tmp/audify_test123"

            result = PathManager.create_temp_directory()

            assert result == Path("/tmp/audify_test123")
            mock_mkdtemp.assert_called_once_with(prefix="audify_")

    def test_create_temp_directory_custom_prefix(self):
        """Test creating temporary directory with custom prefix."""
        with patch("tempfile.mkdtemp") as mock_mkdtemp:
            mock_mkdtemp.return_value = "/tmp/custom_test456"

            result = PathManager.create_temp_directory(prefix="custom_")

            assert result == Path("/tmp/custom_test456")
            mock_mkdtemp.assert_called_once_with(prefix="custom_")

    def test_create_temp_directory_error(self):
        """Test handling errors during temp directory creation."""
        with patch("tempfile.mkdtemp") as mock_mkdtemp:
            mock_mkdtemp.side_effect = OSError("Cannot create temp directory")

            with pytest.raises(OSError, match="Cannot create temp directory"):
                PathManager.create_temp_directory()

    def test_setup_output_paths_new_directory(self, tmp_path):
        """Test setting up output paths with new directory."""
        base_dir = tmp_path / "output"
        title = "test_book"

        audiobook_path, _, final_path, temp_path = PathManager.setup_output_paths(
            base_dir, title
        )

        assert base_dir.exists()
        assert audiobook_path.exists()
        assert audiobook_path == base_dir / title
        assert final_path == audiobook_path / f"{title}.m4b"
        assert temp_path == audiobook_path / f"{title}.tmp.m4b"

    def test_setup_output_paths_custom_extension(self, tmp_path):
        """Test setting up output paths with custom file extension."""
        base_dir = tmp_path / "output"
        title = "test_book"
        extension = ".mp3"

        audiobook_path, _, final_path, temp_path = PathManager.setup_output_paths(
            base_dir, title, file_extension=extension
        )

        assert final_path == audiobook_path / f"{title}.mp3"
        assert temp_path == audiobook_path / f"{title}.tmp.mp3"

    def test_setup_output_paths_existing_directory(self, tmp_path):
        """Test setting up output paths with existing directories."""
        base_dir = tmp_path / "output"
        base_dir.mkdir()
        title = "test_book"
        audiobook_dir = base_dir / title
        audiobook_dir.mkdir()

        audiobook_path, _, _, _ = PathManager.setup_output_paths(
            base_dir, title
        )

        assert audiobook_path.exists()
        assert audiobook_path == base_dir / title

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

    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            ("Imperialismo Ecológico", "imperialismo_ecologico"),
            (
                "A Ordem do Capital (Clara E. Mattei)",
                "a_ordem_do_capital_clara_e_mattei",
            ),
            ("Guerra e Paz – Liev Tolstói", "guerra_e_paz__liev_tolstoi"),
            ("Die weiße Rose", "die_weie_rose"),
            ("三体", "三体"),
            ("Война и мир", "война_и_мир"),
            ("東京物語（映画）", "東京物語_映画"),
            ("東京-大阪", "東京_大阪"),
            ("Cafe\u0301 ひらか\u3099な", "cafe_ひらがな"),
            ("ﬂor 三体", "flor_三体"),
            ("!@#$%^&*()", "book_bf24d65c9b"),
            ("💫", "book_4ece1c94c9"),
            ("(z-library.sk, 1lib.sk, z-lib.sk)", "book_33e3b73d91"),
            # Ordinal indicators, superscripts and fractions fold to ASCII,
            # so they stay on the legacy path and keep their current folder.
            ("Capítulo 1º - O Começo", "capitulo_1__o_comeco"),
            ("Historia de España (Vol. 2º)", "historia_de_espana_vol_2"),
            ("Half a Yellow Sun ½", "half_a_yellow_sun"),
            # MICRO SIGN folds to Greek mu, so this one does change name.
            ("5 µm Microscopy", "5_µm_microscopy"),
            # A Latin slug over the byte limit is clipped and gets a digest.
            (
                "A Ordem do Capital: Como os Economistas Esqueceram o Fascismo "
                "e Como Podemos Recuperá-lo (Clara E. Mattei) "
                "(z-library.sk, 1lib.sk, z-lib.sk)",
                "a_ordem_do_capital_como_os_economistas_esqueceram_o_fascismo"
                "_e_como_podemos_recuperalo_clara_e_mattei_zlibrar_8a49e5e200",
            ),
        ],
    )
    def test_work_folder_names(self, stem, expected):
        """Keep existing Latin paths and give otherwise empty stems a stable name."""
        assert PathManager.clean_file_name(stem) == expected

    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            ("1ª Edição Revista", "1_edicao_revista"),
            ("Nº 5 A Sangue Frio", "n_5_a_sangue_frio"),
            ("E=mc² Uma Biografia", "emc_uma_biografia"),
            ("Brasil: 1º de Abril", "brasil_1_de_abril"),
        ],
    )
    def test_latin_stems_with_ordinal_indicators_keep_the_legacy_name(
        self, stem, expected
    ):
        """A character that folds to ASCII must not reroute a Latin stem."""
        assert PathManager.clean_file_name(stem) == expected

    @pytest.mark.parametrize(
        "titles",
        [
            ("दान", "दिन", "दीन"),
            ("ดิน", "ดุน", "ดีน"),
        ],
    )
    def test_combining_marks_keep_distinct_work_names(self, titles):
        """Vowel signs belong to their base letter, not to the separators."""
        names = [PathManager.clean_file_name(title) for title in titles]

        assert names == list(titles)
        assert len(set(names)) == len(titles)

    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            ("गोदान", "गोदान"),
            ("สี่แผ่นดิน", "สี่แผ่นดิน"),
            ("كِتَاب", "كِتَاب"),
            ("סֵפֶר", "סֵפֶר"),
        ],
    )
    def test_vocalised_scripts_keep_their_letters(self, stem, expected):
        """Harakat and niqqud survive instead of becoming underscores."""
        assert PathManager.clean_file_name(stem) == expected

    def test_shared_download_suffix_does_not_hide_the_book(self):
        suffix = " (z-library.sk, 1lib.sk, z-lib.sk)"
        first = "缠斗  中美经贸重构与全球经济新秩序 (翟东升, 朱煜)"
        a = PathManager.clean_file_name(first + suffix)
        b = PathManager.clean_file_name("東京物語" + suffix)
        assert a.startswith("缠斗_中美经贸")
        assert b.startswith("東京物語_")

    def test_site_labels_without_spaces_are_not_a_title(self):
        suffix = "(z-library.sk,1lib.sk,z-lib.sk)"
        a = PathManager.clean_file_name("🌍 " + suffix)
        b = PathManager.clean_file_name("🌙 " + suffix)
        assert a.startswith("book_")
        assert a != b

    def test_long_work_names_keep_distinct_endings_within_the_byte_limit(self):
        prefix = "三" * 40
        assert PathManager.clean_file_name(prefix) == prefix
        a = PathManager.clean_file_name(prefix + "甲")
        b = PathManager.clean_file_name(prefix + "乙")
        assert a == "三" * 36 + "_404450bf34"
        assert len(b.encode("utf-8")) <= 120
        assert a != b

    @pytest.mark.parametrize(
        "title",
        [
            "東京物語" * 12,
            "Café Society " + "x" * 120 + " 三体",
        ],
    )
    def test_composed_and_decomposed_titles_share_a_long_work_name(self, title):
        """A copy through a filesystem that stores NFD must not change the name."""
        composed = unicodedata.normalize("NFC", title)
        decomposed = unicodedata.normalize("NFD", title)

        assert PathManager.clean_file_name(composed) == PathManager.clean_file_name(
            decomposed
        )

    @pytest.mark.parametrize(
        "title",
        [
            "三体",
            "दान",
            "缠斗  中美经贸重构与全球经济新秩序 (翟东升, 朱煜)",
            "三" * 41,
            "Die weiße Rose " + "a" * 110 + " 三体",
            "Straße ß " + "b" * 110 + " 東京",
        ],
    )
    def test_a_unicode_work_name_cleans_to_itself(self, title):
        """Adopt cleans the stem of a loose M4B again; it must get the same name.

        A long mixed title can lose every non-Latin letter when it is clipped
        while keeping a Latin letter the ASCII policy removes (ß); the clipped
        name has to be in the form the ASCII policy would give it.
        """
        name = PathManager.clean_file_name(title)

        assert PathManager.clean_file_name(name) == name
        assert len(name.encode("utf-8")) <= MAX_FILESYSTEM_NAME_BYTES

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

    def test_safe_remove_file_existing_file(self, tmp_path):
        """Test safely removing an existing file."""
        test_file = tmp_path / "test.txt"
        test_file.touch()

        result = PathManager.safe_remove_file(test_file)

        assert result is True
        assert not test_file.exists()

    def test_safe_remove_file_missing_file_ok(self, tmp_path):
        """Test safely removing a missing file with missing_ok=True."""
        missing_file = tmp_path / "missing.txt"

        result = PathManager.safe_remove_file(missing_file, missing_ok=True)

        assert result is True

    def test_safe_remove_file_missing_file_not_ok(self, tmp_path):
        """Test safely removing a missing file with missing_ok=False."""
        missing_file = tmp_path / "missing.txt"

        result = PathManager.safe_remove_file(missing_file, missing_ok=False)

        assert result is False

    def test_safe_remove_file_permission_error(self, tmp_path):
        """Test handling permission errors during file removal."""
        test_file = tmp_path / "test.txt"
        test_file.touch()

        with patch.object(Path, "unlink") as mock_unlink:
            mock_unlink.side_effect = PermissionError("Permission denied")

            result = PathManager.safe_remove_file(test_file)

            assert result is False


class TestPathManagerGetAvailablefile_name:
    """Test cases for PathManager.get_available_file_name method."""

    def test_get_available_file_name_no_existing_file(self, tmp_path):
        """Test get_available_file_name when no file exists."""
        directory = tmp_path
        base_name = "test_file"
        extension = ".txt"

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "test_file.txt"
        assert result == expected

    def test_get_available_file_name_extension_without_dot(self, tmp_path):
        """Test get_available_file_name with extension without leading dot."""
        directory = tmp_path
        base_name = "test_file"
        extension = "txt"

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "test_file.txt"
        assert result == expected

    def test_get_available_file_name_extension_with_dot(self, tmp_path):
        """Test get_available_file_name with extension with leading dot."""
        directory = tmp_path
        base_name = "test_file"
        extension = ".txt"

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "test_file.txt"
        assert result == expected

    def test_get_available_file_name_file_exists_increment_counter(self, tmp_path):
        """Test get_available_file_name when original file exists."""
        directory = tmp_path
        base_name = "test_file"
        extension = ".txt"

        # Create the original file
        original_file = directory / "test_file.txt"
        original_file.touch()

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "test_file_1.txt"
        assert result == expected

    def test_get_available_file_name_multiple_files_exist(self, tmp_path):
        """Test get_available_file_name when multiple numbered files exist."""
        directory = tmp_path
        base_name = "test_file"
        extension = ".txt"

        # Create multiple files
        (directory / "test_file.txt").touch()
        (directory / "test_file_1.txt").touch()
        (directory / "test_file_2.txt").touch()

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "test_file_3.txt"
        assert result == expected

    def test_get_available_file_name_empty_base_name(self, tmp_path):
        """Test get_available_file_name with empty base name."""
        directory = tmp_path
        base_name = ""
        extension = ".txt"

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / ".txt"
        assert result == expected

    def test_get_available_file_name_empty_extension(self, tmp_path):
        """Test get_available_file_name with empty extension."""
        directory = tmp_path
        base_name = "test_file"
        extension = ""

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "test_file"
        assert result == expected

    def test_get_available_file_name_special_characters_in_base_name(self, tmp_path):
        """Test get_available_file_name with special characters in base name."""
        directory = tmp_path
        base_name = "test-file with spaces"
        extension = ".txt"

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "test-file with spaces.txt"
        assert result == expected

    def test_get_available_file_name_complex_extension(self, tmp_path):
        """Test get_available_file_name with complex extension."""
        directory = tmp_path
        base_name = "archive"
        extension = ".tar.gz"

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "archive.tar.gz"
        assert result == expected

    @patch("pathlib.Path.exists")
    def test_get_available_file_name_safety_limit_reached(self, mock_exists, tmp_path):
        """Test get_available_file_name raises ValueError when safety limit is reached.
        """
        directory = tmp_path
        base_name = "test_file"
        extension = ".txt"

        # Mock exists to always return True (file always exists)
        mock_exists.return_value = True

        with pytest.raises(ValueError, match="Could not find available file_name"):
            PathManager.get_available_file_name(directory, base_name, extension)

    def test_get_available_file_name_counter_at_limit_minus_one(self, tmp_path):
        """Test get_available_file_name works at counter 1000."""
        directory = tmp_path
        base_name = "test_file"
        extension = ".txt"

        # Create files from test_file.txt to test_file_999.txt
        # This will force the method to return test_file_1000.txt
        (directory / "test_file.txt").touch()
        for i in range(1, 1000):
            (directory / f"test_file_{i}.txt").touch()

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "test_file_1000.txt"
        assert result == expected

    def test_get_available_file_name_directory_path_object(self, tmp_path):
        """Test get_available_file_name with Path object as directory."""
        directory = Path(tmp_path)
        base_name = "test_file"
        extension = ".txt"

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "test_file.txt"
        assert result == expected
        assert isinstance(result, Path)

    def test_get_available_file_name_preserves_path_type(self, tmp_path):
        """Test that get_available_file_name returns Path object."""
        directory = tmp_path
        base_name = "test_file"
        extension = ".txt"

        result = PathManager.get_available_file_name(directory, base_name, extension)

        assert isinstance(result, Path)

    def test_get_available_file_name_counter_formatting(self, tmp_path):
        """Test that counter is properly formatted in file_name."""
        directory = tmp_path
        base_name = "test"
        extension = ".txt"

        # Create files to test counter formatting
        (directory / "test.txt").touch()
        (directory / "test_1.txt").touch()
        (directory / "test_2.txt").touch()
        (directory / "test_3.txt").touch()
        (directory / "test_4.txt").touch()
        (directory / "test_5.txt").touch()
        (directory / "test_6.txt").touch()
        (directory / "test_7.txt").touch()
        (directory / "test_8.txt").touch()
        (directory / "test_9.txt").touch()

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "test_10.txt"
        assert result == expected

    def test_get_available_file_name_with_numeric_base_name(self, tmp_path):
        """Test get_available_file_name with numeric base name."""
        directory = tmp_path
        base_name = "123"
        extension = ".txt"

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "123.txt"
        assert result == expected

    def test_get_available_file_name_unicode_characters(self, tmp_path):
        """Test get_available_file_name with unicode characters in base name."""
        directory = tmp_path
        base_name = "tëst_fïlé"
        extension = ".txt"

        result = PathManager.get_available_file_name(directory, base_name, extension)

        expected = directory / "tëst_fïlé.txt"
        assert result == expected
