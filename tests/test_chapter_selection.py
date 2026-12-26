import logging
import tempfile
from unittest.mock import MagicMock, Mock, patch

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from audify.api.app import app
from audify.cli import cli
from audify.utils.chapter_selection import (
    filter_chapters,
    format_chapter_selection,
    parse_chapter_selection,
    select_chapters,
)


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
        creator = Mock()
        creator.synthesize.return_value = "/path/to/output"
        mock_get_creator.return_value = creator
        with tempfile.NamedTemporaryFile(suffix=".epub") as book:
            result = CliRunner().invoke(
                cli, ["--chapters", "7-9,12", "--confirm", book.name]
            )
        assert result.exit_code == 0, result.output
        assert "Chapters: 7-9,12" in result.output
        kwargs = mock_get_creator.call_args.kwargs
        assert kwargs["chapter_selection"] == [7, 8, 9, 12]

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
                "audify.audiobook_creator.AudiobookEpubCreator",
                return_value=creator,
            ) as mock_cls,
        ):
            response = self.client.post(
                "/audiobook", files=self._upload(), data={"chapters": "2-3"}
            )
        assert response.status_code == 200
        assert mock_cls.call_args.kwargs["chapter_selection"] == [2, 3]
