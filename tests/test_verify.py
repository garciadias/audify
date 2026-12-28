#!/usr/bin/env python3
"""
Unit tests for the verify module (audiobook verification/comparison).
"""

import json
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import pytest

from audify.verify import (
    AudiobookVerifier,
    Chapter,
    DurationHint,
    MissingChapter,
    VerifyReport,
    _parse_ffmetadata_from_bytes,
)


class TestChapterDataClass:
    """Test Chapter dataclass."""

    def test_chapter_creation(self):
        """Test creating a Chapter instance."""
        ch = Chapter(number=1, title="Chapter One", index=0)
        assert ch.number == 1
        assert ch.title == "Chapter One"
        assert ch.index == 0

    def test_chapter_equality(self):
        """Test Chapter equality."""
        ch1 = Chapter(number=1, title="Chapter One", index=0)
        ch2 = Chapter(number=1, title="Chapter One", index=0)
        ch3 = Chapter(number=2, title="Chapter Two", index=1)
        assert ch1 == ch2
        assert ch1 != ch3

    def test_chapter_hash(self):
        """Test Chapter is hashable."""
        ch1 = Chapter(number=1, title="Chapter One", index=0)
        ch2 = Chapter(
            number=1, title="Chapter One", index=1
        )  # Different index, same hash
        assert hash(ch1) == hash(ch2)

    def test_chapter_repr(self):
        """Test Chapter string representation."""
        ch = Chapter(number=1, title="Chapter One", index=0)
        assert "Chapter One" in repr(ch)


class TestParseFFMetadata:
    """Test FFMETADATA1 parsing from byte data."""

    def test_parse_ffmetadata_basic(self):
        """Test parsing basic FFMETADATA1 format."""
        metadata = b"""[CHAPTER]
TIMEBASE=1/1000
START=0
END=1000
title=Chapter 1
[CHAPTER]
TIMEBASE=1/1000
START=1000
END=2000
title=Chapter 2
"""
        chapters = _parse_ffmetadata_from_bytes(metadata)
        assert len(chapters) == 2
        assert chapters[0].title == "Chapter 1"
        assert chapters[1].title == "Chapter 2"

    def test_parse_ffmetadata_with_whitespace(self):
        """Test parsing FFMETADATA1 with varying whitespace."""
        metadata = b"""  [CHAPTER]
  TIMEBASE=1/1000
  START=0
  END=1000
  title=Chapter 1
"""
        chapters = _parse_ffmetadata_from_bytes(metadata)
        assert len(chapters) == 1
        assert chapters[0].title == "Chapter 1"

    def test_parse_ffmetadata_no_chapters(self):
        """Test parsing FFMETADATA1 with no chapters."""
        metadata = b"""[METADATA]
key=value
"""
        chapters = _parse_ffmetadata_from_bytes(metadata)
        assert len(chapters) == 0

    def test_parse_ffmetadata_missing_title(self):
        """Test parsing chapter without title (should generate default)."""
        metadata = b"""[CHAPTER]
TIMEBASE=1/1000
START=0
END=1000
"""
        chapters = _parse_ffmetadata_from_bytes(metadata)
        assert len(chapters) == 1
        assert chapters[0].title.startswith("Chapter")


class TestVerifyReportDataClass:
    """Test VerifyReport dataclass."""

    def test_report_creation(self):
        """Test creating a VerifyReport."""
        source_chapters = [Chapter(1, "Source Chapter 1", 0)]
        audiobook_chapters = [Chapter(1, "Source Chapter 1", 0)]

        report = VerifyReport(
            source_path=Path("/test/source.epub"),
            audiobook_path=Path("/test/audio.m4b"),
            source_chapters=source_chapters,
            audiobook_chapters=audiobook_chapters,
            source_type="epub",
            source_word_count=1000,
        )

        assert report.total_source == 1
        assert report.total_audiobook == 1
        assert not report.has_missing_chapters()
        assert not report.has_extra_chapters()
        assert not report.has_order_issues()

    def test_report_with_missing_chapters(self):
        """Test report with missing chapters."""
        report = VerifyReport(
            source_path=Path("/test/source.epub"),
            audiobook_path=Path("/test/audio.m4b"),
            source_chapters=[Chapter(1, "Ch1", 0), Chapter(2, "Ch2", 1)],
            audiobook_chapters=[Chapter(1, "Ch1", 0)],
            source_type="epub",
            source_word_count=1000,
            missing=[MissingChapter(2, "Ch2", 1)],
        )

        assert report.has_missing_chapters()
        assert not report.has_extra_chapters()


class TestAudiobookVerifierMocked:
    """Test AudiobookVerifier using mocked file I/O."""

    @patch("audify.verify._load_epub_source")
    @patch("audify.verify.extract_chapters_from_m4b")
    def test_verifier_matching_chapters(self, mock_audio, mock_source):
        """Test verifier with matching chapters."""
        source_chapters = [
            Chapter(1, "Chapter One", 0),
            Chapter(2, "Chapter Two", 1),
        ]
        mock_source.return_value = (source_chapters, 5000)
        mock_audio.return_value = source_chapters

        with patch("pathlib.Path.exists", return_value=True):
            verifier = AudiobookVerifier(
                Path("/test/book.epub"),
                Path("/test/audio.m4b"),
            )

            report = verifier.verify()

            assert report.total_source == 2
            assert report.total_audiobook == 2
            assert report.matched == 2


class TestAudiobookVerifierIntegration:
    """Integration tests using real files (if available)."""

    def test_verifier_missing_files(self):
        """Test verifier raises error for missing files."""
        with pytest.raises(FileNotFoundError):
            AudiobookVerifier(
                Path("/nonexistent/source.epub"),
                Path("/nonexistent/audio.m4b"),
            )

    @patch("audify.verify._load_epub_source")
    @patch("audify.verify.extract_chapters_from_m4b")
    def test_verifier_file_detection(self, mock_audio, mock_source):
        """Test verifier detects file types."""
        mock_source.return_value = ([], 1000)
        mock_audio.return_value = []

        with patch("pathlib.Path.exists", return_value=True):
            verifier = AudiobookVerifier(
                Path("/test/book.epub"),
                Path("/test/audio.m4b"),
            )

            assert verifier.source_type == "epub"


class TestChapterComparison:
    """Test chapter comparison logic."""

    @patch("audify.verify._load_epub_source")
    @patch("audify.verify.extract_chapters_from_m4b")
    def test_missing_chapters_detection(self, mock_audio, mock_source):
        """Test detection of missing chapters."""
        source_chapters = [
            Chapter(1, "Chapter One", 0),
            Chapter(2, "Chapter Two", 1),
            Chapter(3, "Chapter Three", 2),
        ]
        audiobook_chapters = [
            Chapter(1, "Chapter One", 0),
            Chapter(3, "Chapter Three", 1),
        ]

        mock_source.return_value = (source_chapters, 5000)
        mock_audio.return_value = audiobook_chapters

        with patch("pathlib.Path.exists", return_value=True):
            verifier = AudiobookVerifier(
                Path("/test/book.epub"),
                Path("/test/audio.m4b"),
            )

            report = verifier.verify()

            assert report.total_source == 3
            assert report.total_audiobook == 2
            assert len(report.missing) == 1
            assert report.missing[0].title == "Chapter Two"


class TestDurationAnalysis:
    """Test duration estimation."""

    def test_duration_hint_dataclass(self):
        """Test DurationHint creation and ratio calculation."""
        hint = DurationHint(
            source_word_count=4500,
            expected_duration_s=3600,
            actual_duration_s=3600,
            ratio=1.0,
        )

        assert hint.source_word_count == 4500
        assert hint.expected_duration_s == 3600
        assert hint.actual_duration_s == 3600
        assert hint.ratio == 1.0


class TestJsonGeneration:
    """Test JSON report generation."""

    @patch("audify.verify._load_epub_source")
    @patch("audify.verify.extract_chapters_from_m4b")
    def test_generate_report_json(self, mock_audio, mock_source):
        """Test generating JSON report."""
        source_chapters = [Chapter(1, "Chapter One", 0)]
        audiobook_chapters = [Chapter(1, "Chapter One", 0)]

        mock_source.return_value = (source_chapters, 5000)
        mock_audio.return_value = audiobook_chapters

        with patch("pathlib.Path.exists", return_value=True):
            verifier = AudiobookVerifier(
                Path("/test/book.epub"),
                Path("/test/audio.m4b"),
            )

            json_report = verifier.generate_report()

            assert "source" in json_report
            assert "audiobook" in json_report
            assert "summary" in json_report
            assert json_report["summary"]["source_chapters"] == 1
            assert json_report["summary"]["audiobook_chapters"] == 1


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_unsupported_file_format(self):
        """Test error on unsupported file format."""
        with patch("pathlib.Path.exists", return_value=True):
            with pytest.raises(ValueError, match="Unsupported source format"):
                AudiobookVerifier(
                    Path("/test/book.txt"),
                    Path("/test/audio.m4b"),
                )

    @patch("audify.verify._load_epub_source")
    @patch("audify.verify.extract_chapters_from_m4b")
    def test_empty_chapters(self, mock_audio, mock_source):
        """Test handling of empty chapter lists."""
        mock_source.return_value = ([], 0)
        mock_audio.return_value = []

        with patch("pathlib.Path.exists", return_value=True):
            verifier = AudiobookVerifier(
                Path("/test/book.epub"),
                Path("/test/audio.m4b"),
            )

            report = verifier.verify()

            assert report.total_source == 0
            assert report.total_audiobook == 0
            assert report.overall_match_percentage == 0.0


class TestVerifyReportFields:
    """Guard against report fields that nothing reads."""

    def test_report_exposes_no_write_only_fields(self):
        """Every VerifyReport field has a reader.

        ``unmatched_source`` and ``unmatched_audio`` were filled in by
        ``verify()`` and read by nobody (PIPE-20). Adding a field means
        updating this list, which is the moment to find its reader.
        """
        assert {f.name for f in fields(VerifyReport)} == {
            "source_path",
            "audiobook_path",
            "source_chapters",
            "audiobook_chapters",
            "source_type",
            "source_word_count",
            "missing",
            "extra",
            "order_violations",
            "matched",
            "duration_hint",
            "missing_episodes",
        }


class TestIncompleteLibraryItem:
    """An audiobook inside an item the run published as incomplete."""

    @patch("audify.verify._load_epub_source")
    @patch("audify.verify.extract_chapters_from_m4b")
    def test_the_report_names_the_episodes_the_item_lacks(
        self, mock_audio, mock_source, tmp_path, capsys
    ):
        chapters = [Chapter(1, "Chapter One", 0)]
        mock_source.return_value = (chapters, 500)
        mock_audio.return_value = chapters
        item = tmp_path / "Author" / "A Book"
        item.mkdir(parents=True)
        (item / ".audify.json").write_text(
            json.dumps({"missing_episodes": [2, 5]}), encoding="utf-8"
        )
        audiobook = item / "A Book.m4b"
        audiobook.write_bytes(b"not really audio")
        source = tmp_path / "book.epub"
        source.write_bytes(b"not really an epub")

        verifier = AudiobookVerifier(source, audiobook)

        assert verifier.verify().missing_episodes == (2, 5)
        assert verifier.generate_report()["summary"]["item_missing_episodes"] == [
            2,
            5,
        ]
        verifier.print_report()
        printed = capsys.readouterr().out
        assert "Episodes 2, 5 are missing" in printed

    @patch("audify.verify._load_epub_source")
    @patch("audify.verify.extract_chapters_from_m4b")
    def test_an_audiobook_outside_a_library_item_says_nothing(
        self, mock_audio, mock_source, tmp_path
    ):
        mock_source.return_value = ([], 0)
        mock_audio.return_value = []
        audiobook = tmp_path / "work" / "a_book.m4b"
        audiobook.parent.mkdir()
        audiobook.write_bytes(b"not really audio")
        source = tmp_path / "book.epub"
        source.write_bytes(b"not really an epub")

        report = AudiobookVerifier(source, audiobook).verify()

        assert report.missing_episodes == ()


class TestSourceParsedOnce:
    """The source file is parsed once per verification run."""

    @patch("audify.verify.extract_chapters_from_m4b")
    @patch("audify.verify.EpubReader")
    def test_epub_source_is_parsed_once(self, mock_reader_cls, mock_audio):
        """Chapter extraction and the word count share one EpubReader."""
        reader = mock_reader_cls.return_value
        reader.get_chapters.return_value = ["<p>one two three</p>"]
        reader.get_chapter_title.return_value = "Chapter One"
        reader.extract_text.return_value = "one two three"
        mock_audio.return_value = [Chapter(1, "Chapter One", 0)]

        with patch("pathlib.Path.exists", return_value=True):
            verifier = AudiobookVerifier(
                Path("/test/book.epub"),
                Path("/test/audio.m4b"),
            )

        assert mock_reader_cls.call_count == 1
        assert verifier._word_count == 3

    @patch("audify.verify.extract_chapters_from_m4b")
    @patch("audify.verify.PdfReader")
    def test_pdf_source_is_parsed_once(self, mock_reader_cls, mock_audio):
        """Chapter extraction and the word count share one PdfReader.

        The chapter is titled from the reader's own path, so the reader is
        the only thing the extraction needs.
        """
        reader = mock_reader_cls.return_value
        reader.path = Path("/test/book.pdf")
        reader.cleaned_text = "one two three four"
        mock_audio.return_value = [Chapter(1, "book", 0)]

        with patch("pathlib.Path.exists", return_value=True):
            verifier = AudiobookVerifier(
                Path("/test/book.pdf"),
                Path("/test/audio.m4b"),
            )

        assert mock_reader_cls.call_count == 1
        assert verifier._word_count == 4
        assert [chapter.title for chapter in verifier._raw_chapters] == ["book"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
