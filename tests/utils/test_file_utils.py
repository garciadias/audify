import unicodedata

import pytest

from audify.utils.file_utils import MAX_FILESYSTEM_NAME_BYTES, PathManager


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

    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            ("Imperialismo Ecológico", "imperialismo_ecologico"),
            (
                "A Ordem do Capital (Clara E. Mattei)",
                "a_ordem_do_capital_clara_e_mattei",
            ),
            # A word separator the cleaner removes leaves one underscore, not
            # two, so cleaning the name again gives the same name.
            ("Guerra e Paz – Liev Tolstói", "guerra_e_paz_liev_tolstoi"),
            ("O Capital - Volume I (Karl Marx)", "o_capital_volume_i_karl_marx"),
            ("1984 — George Orwell", "1984_george_orwell"),
            (
                "Sapiens: Uma Breve História da Humanidade – Yuval Noah Harari",
                "sapiens_uma_breve_historia_da_humanidade_yuval_noah_harari",
            ),
            ("Vigiar e Punir / Michel Foucault", "vigiar_e_punir_michel_foucault"),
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
            # so they take the legacy policy rather than the Unicode one.
            ("Capítulo 1º - O Começo", "capitulo_1_o_comeco"),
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

    @pytest.mark.parametrize(
        "title",
        [
            "Guerra e Paz – Liev Tolstói",
            "O Capital - Volume I (Karl Marx)",
            "Capítulo 1º - O Começo",
            "Historia de España (Vol. 2º)",
            "A Ordem do Capital (Clara E. Mattei)",
            "Die weiße Rose",
            "!@#$%^&*()",
            "A Ordem do Capital: Como os Economistas Esqueceram o Fascismo "
            "e Como Podemos Recuperá-lo (Clara E. Mattei) "
            "(z-library.sk, 1lib.sk, z-lib.sk)",
        ],
    )
    def test_a_legacy_work_name_cleans_to_itself(self, title):
        """Adopt cleans the stem of a loose M4B again; it must get the same name.

        A separator the ASCII policy removes used to leave two underscores
        where the name it produced has one, so the M4B of such a book was
        looked for under a name no run had ever written.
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
