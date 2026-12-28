import logging
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from audify.api.app import app
from audify.cli import cli
from audify.utils.chapter_selection import (
    MAX_CHAPTER_NUMBER,
    filter_chapters,
    format_chapter_selection,
    kept_chapter_numbers,
    label_titles_with_book_numbers,
    parse_chapter_selection,
    select_chapters,
    selection_folder_suffix,
)
from tests.fixtures.creators import stub_creator


class TestParseChapterSelection:
    def test_none_and_blank_mean_all_chapters(self):
        assert parse_chapter_selection(None) is None
        assert parse_chapter_selection("   ") is None

    def test_single_and_range(self):
        assert parse_chapter_selection("7") == [7]
        assert parse_chapter_selection("7-9") == [7, 8, 9]

    def test_mixed_list_is_sorted_and_deduplicated(self):
        assert parse_chapter_selection("9-10, 3, 9") == [3, 9, 10]

    @pytest.mark.parametrize("spec", ["0", "5-3", "abc", "3-", ",", "1,,2"])
    def test_invalid_specs_raise(self, spec):
        with pytest.raises(ValueError, match="chapter selection|Invalid|Empty|1-based"):
            parse_chapter_selection(spec)


class TestSelectChapters:
    def test_no_selection_returns_all(self):
        chapters = ["a", "b", "c"]
        assert select_chapters(chapters, None) == chapters

    def test_selection_keeps_reader_order(self):
        chapters = ["a", "b", "c", "d"]
        assert select_chapters(chapters, [4, 2]) == ["b", "d"]

    def test_out_of_range_is_ignored(self):
        assert select_chapters(["a", "b"], [1, 5]) == ["a"]


class TestFilterChapters:
    CHAPTERS = [f"ch{i}" for i in range(1, 11)]

    def test_no_selection_no_cap_returns_all(self):
        assert filter_chapters(self.CHAPTERS, None, None) == self.CHAPTERS

    def test_selection_then_cap(self):
        assert filter_chapters(self.CHAPTERS, [3, 4, 5, 9], 2) == ["ch3", "ch4"]

    def test_numbers_beyond_the_book_are_ignored_with_a_warning(self, caplog):
        with caplog.at_level(logging.WARNING):
            result = filter_chapters(self.CHAPTERS, [10, 11, 12], None)
        assert result == ["ch10"]
        assert "[11, 12]" in caplog.text

    def test_selection_matching_nothing_raises(self):
        with pytest.raises(ValueError, match="matches none of the 10"):
            filter_chapters(self.CHAPTERS, [20, 21], None)


class TestFormatChapterSelection:
    @pytest.mark.parametrize(
        ("selection", "expected"),
        [([7], "7"), ([7, 8, 9], "7-9"), ([3, 5, 9, 10, 11], "3,5,9-11")],
    )
    def test_compact_form(self, selection, expected):
        assert format_chapter_selection(selection) == expected

    def test_round_trip(self):
        spec = "2,4-6,9"
        assert format_chapter_selection(parse_chapter_selection(spec)) == spec


class TestChaptersCliOption:
    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension", return_value=".epub")
    def test_selection_reaches_the_creator(self, mock_ext, mock_get_creator):
        creator = stub_creator()
        creator.synthesize.return_value = "/path/to/output"
        mock_get_creator.return_value = creator
        with tempfile.NamedTemporaryFile(suffix=".epub") as book:
            result = CliRunner().invoke(
                cli, ["--chapters", "7-9,12", "--confirm", book.name]
            )
        assert result.exit_code == 0, result.output
        assert "Chapters: 7-9,12" in result.output
        settings = mock_get_creator.call_args.args[1]
        assert settings.scope.chapter_selection == (7, 8, 9, 12)

    @pytest.mark.parametrize(
        ("flag", "expected"), [([], False), (["--replace-item"], True)]
    )
    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension", return_value=".epub")
    def test_replace_item_reaches_the_creator(
        self, mock_ext, mock_get_creator, flag, expected, tmp_path
    ):
        creator = stub_creator()
        creator.synthesize.return_value = "/path/to/output"
        mock_get_creator.return_value = creator
        with tempfile.NamedTemporaryFile(suffix=".epub") as book:
            result = CliRunner().invoke(
                cli,
                [
                    *flag,
                    "--library-root",
                    str(tmp_path / "library"),
                    "--confirm",
                    book.name,
                ],
            )
        assert result.exit_code == 0, result.output
        delivery = mock_get_creator.call_args.args[1].delivery
        assert delivery.library_root == (tmp_path / "library").resolve()
        assert delivery.replace_item is expected

    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension", return_value=".epub")
    def test_replace_item_without_a_library_root_publishes_nothing(
        self, mock_ext, mock_get_creator
    ):
        """There is no Library item to replace when nothing is published."""
        creator = stub_creator()
        creator.synthesize.return_value = "/path/to/output"
        mock_get_creator.return_value = creator
        with tempfile.NamedTemporaryFile(suffix=".epub") as book:
            result = CliRunner().invoke(
                cli, ["--replace-item", "--confirm", book.name]
            )
        assert result.exit_code == 0, result.output
        assert mock_get_creator.call_args.args[1].publishes is False

    @patch("audify.convert.get_creator")
    def test_malformed_selection_is_a_usage_error(self, mock_get_creator):
        with tempfile.NamedTemporaryFile(suffix=".epub") as book:
            result = CliRunner().invoke(cli, ["--chapters", "9-3", book.name])
        assert result.exit_code == 2
        assert "Invalid value for '--chapters'" in result.output
        mock_get_creator.assert_not_called()


class TestChaptersApiField:
    client = TestClient(app)

    def _upload(self):
        return {"file": ("book.epub", b"PK fake epub", "application/epub+zip")}

    def test_malformed_selection_is_a_400(self):
        response = self.client.post(
            "/audiobook", files=self._upload(), data={"chapters": "0"}
        )
        assert response.status_code == 400
        assert "1-based" in response.json()["detail"]

    def test_selection_reaches_the_epub_creator(self, tmp_path):
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        (output_dir / "book.m4b").write_bytes(b"fake m4b")
        creator = MagicMock()
        creator.synthesize.return_value = output_dir
        with (
            patch("audify.api.app.os.remove"),
            patch(
                "audify.convert.AudiobookEpubCreator",
                return_value=creator,
            ) as mock_cls,
        ):
            response = self.client.post(
                "/audiobook", files=self._upload(), data={"chapters": "2-3"}
            )
        assert response.status_code == 200
        settings = mock_cls.call_args.kwargs["settings"]
        assert settings.scope.chapter_selection == (2, 3)


class TestSelectionBounds:
    def test_huge_range_is_rejected_without_expanding_it(self):
        start = time.monotonic()
        with pytest.raises(ValueError, match="above the limit"):
            parse_chapter_selection("1-999999999")
        assert time.monotonic() - start < 0.1

    def test_limit_is_inclusive(self):
        assert parse_chapter_selection(str(MAX_CHAPTER_NUMBER)) == [MAX_CHAPTER_NUMBER]
        with pytest.raises(ValueError, match="above the limit"):
            parse_chapter_selection(str(MAX_CHAPTER_NUMBER + 1))

    @pytest.mark.parametrize("spec", ["7 - 9", " 7-9 ", "7 -9", "7- 9"])
    def test_spaces_inside_a_range_are_allowed(self, spec):
        assert parse_chapter_selection(spec) == [7, 8, 9]


class TestBookNumbers:
    def test_kept_numbers_follow_selection_then_cap(self):
        assert kept_chapter_numbers(20, [3, 5, 9, 11], 3) == [3, 5, 9]
        assert kept_chapter_numbers(4, None, None) == [1, 2, 3, 4]
        assert kept_chapter_numbers(10, [9, 10, 11], None) == [9, 10]

    def test_titles_are_labelled_with_book_numbers(self):
        assert label_titles_with_book_numbers(["A", "B"], [7, 9]) == [
            "(ch. 7) A",
            "(ch. 9) B",
        ]

    def test_no_numbers_leaves_titles_alone(self):
        assert label_titles_with_book_numbers(["A"], None) == ["A"]
        assert label_titles_with_book_numbers(["A", "B"], [1]) == ["A", "B"]

    def test_graph_confirm_node_shows_book_numbers(self):
        from audify.qa.nodes.confirm import confirm_node

        creator = MagicMock()
        creator.confirm = False
        creator.source_chapter_numbers = [7, 9]
        confirm_node(
            {"creator": creator, "chapter_titles": ["A", "B"], "chapters": ["a", "b"]}
        )
        creator.progress.print_table_of_contents.assert_called_once_with(
            ["(ch. 7) A", "(ch. 9) B"]
        )


class TestSelectionOutputFolder:
    """A selection must not resume from the full book's episode files."""

    def _paths(self, tmp_path, selection):
        from audify.audiobook_creator import AudiobookCreator

        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.output_base_dir = tmp_path
        creator.chapter_selection = selection
        creator._setup_paths(Path("book"))
        return creator

    def test_selection_gets_its_own_folder(self, tmp_path):
        full = self._paths(tmp_path, None)
        (full.episodes_path / "episode_001.mp3").write_bytes(b"chapter 1 audio")
        selected = self._paths(tmp_path, [3, 5])

        assert full.audiobook_path.name == "book"
        assert selected.audiobook_path.name == "book_chapters_3_5"
        assert not (selected.episodes_path / "episode_001.mp3").exists()

    def test_same_selection_resumes_in_the_same_folder(self, tmp_path):
        first = self._paths(tmp_path, [7, 8, 9, 20])
        again = self._paths(tmp_path, [7, 8, 9, 20])
        assert first.audiobook_path == again.audiobook_path
        assert first.audiobook_path.name == "book_chapters_7-9_20"

    def test_long_selection_folder_name_is_bounded(self):
        suffix = selection_folder_suffix(list(range(1, 200, 2)))
        assert suffix.startswith("_chapters_1-199_")
        assert len(suffix) < 40
        assert selection_folder_suffix(list(range(1, 200, 2))) == suffix
        assert selection_folder_suffix(None) == ""

    def test_synthesize_only_names_the_selection_folder(self, tmp_path, caplog):
        creator = self._paths(tmp_path, [3, 5])
        creator.verify_tts_provider_available = Mock()
        with caplog.at_level(logging.ERROR):
            assert creator._synthesize_from_existing_scripts() == []
        assert "same --chapters value" in caplog.text
        assert "book_chapters_3_5" in caplog.text


class TestChaptersApiPdf:
    client = TestClient(app)

    def test_chapters_with_a_pdf_is_a_400(self):
        response = self.client.post(
            "/audiobook",
            files={"file": ("doc.pdf", b"%PDF-1.4 fake", "application/pdf")},
            data={"chapters": "2-3"},
        )
        assert response.status_code == 400
        assert "EPUB uploads only" in response.json()["detail"]


@pytest.mark.parametrize(
    ("selection", "max_chapters", "label"),
    [
        (None, None, None),
        ([2, 3, 4, 5], None, "2-5"),
        ([3, 5, 9, 10, 11], None, "3,5,9-11"),
        (None, 3, "1-3"),
        (None, 1, "1"),
        ([2, 3, 4, 5], 2, "2-3"),
    ],
)
def test_selection_label(selection, max_chapters, label):
    from audify.utils.chapter_selection import selection_label

    assert selection_label(selection, max_chapters) == label


@pytest.mark.parametrize(
    ("name", "selection"),
    [
        ("novel", None),
        ("novel_chapters_2-14", "2-14"),
        ("novel_chapters_3_5_9-11", "3,5,9-11"),
    ],
)
def test_folder_selection(name, selection):
    from audify.utils.chapter_selection import folder_selection

    assert folder_selection(name) == selection


def test_a_long_selection_folder_matches_its_full_list():
    """A long selection is a digest in the folder name; it still equals the
    selection it was made from, and no other."""
    from audify.utils.chapter_selection import (
        folder_selection,
        same_selection,
        selection_folder_suffix,
        selection_label,
    )

    numbers = list(range(1, 60, 2))
    folder = "novel" + selection_folder_suffix(numbers)
    recorded = folder_selection(folder)
    assert recorded is not None
    assert "_" in recorded  # the digest form, e.g. 1-59_d64cbb5ea2
    assert same_selection(recorded, selection_label(numbers, None))
    assert same_selection(selection_label(numbers, None), recorded)
    assert not same_selection(recorded, selection_label(numbers[:-1], None))
    assert not same_selection(recorded, None)


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [(None, None, True), ("2-14", "2-14", True), ("2-14", "2-6", False),
     (None, "1-3", False)],
)
def test_same_selection(a, b, same):
    from audify.utils.chapter_selection import same_selection

    assert same_selection(a, b) is same
