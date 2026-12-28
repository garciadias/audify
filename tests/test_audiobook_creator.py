#!/usr/bin/env python3
"""
Simplified tests for audify.audiobook_creator module focusing on testable components.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, Mock, mock_open, patch

import pytest
from ebooklib import epub
from pydub import AudioSegment

from audify.audiobook_creator import (
    AudiobookCreator,
    AudiobookEpubCreator,
    DirectoryAudiobookCreator,
    LLMClient,
)
from audify.readers.ebook import EpubReader
from audify.utils.api_config import TTSAPIConfig
from audify.utils.prompts import AUDIOBOOK_PROMPT


def create_mock_text_file():
    """Create a mock text file for testing saving cleaned text."""
    content = "This is a test text file with unsupported format."
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as temp_file:
        temp_path = Path(temp_file.name)
        temp_path.write_text(content, encoding="utf-8")
    return temp_path


class TestLLMClient:
    """Test cases for LLMClient class."""

    def test_init_default_values(self):
        """Test LLMClient initialization with default values."""
        with patch("audify.audiobook_creator.OllamaAPIConfig") as mock_config:
            LLMClient()
            mock_config.assert_called_once_with(
                base_url="http://localhost:11434",
                model="magistral:24b",  # Updated to current default
            )

    def test_generate_audiobook_script_success(self):
        """Test successful audiobook script generation."""
        with patch("audify.audiobook_creator.OllamaAPIConfig") as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.generate.return_value = (
                "Generated audiobook script content"
            )
            mock_config.return_value = mock_config_instance

            client = LLMClient()

            with patch("audify.audiobook_creator.clean_text") as mock_clean:
                mock_clean.return_value = "Cleaned script content"

                result = client.generate_audiobook_script("test chapter", None)

                assert result == "Cleaned script content"
                mock_clean.assert_called_once_with("Generated audiobook script content")

    def test_generate_audiobook_script_empty_response(self):
        """Test handling of empty LLM response."""
        with patch("audify.audiobook_creator.OllamaAPIConfig") as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.generate.return_value = ""
            mock_config.return_value = mock_config_instance

            client = LLMClient()

            result = client.generate_audiobook_script("test chapter", None)

            expected = "Error: Unable to generate script for this content."
            assert result == expected

    def test_generate_audiobook_script_with_language(self):
        """Test audiobook script generation with language translation."""
        with patch("audify.audiobook_creator.OllamaAPIConfig") as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.generate.return_value = "Generated script"
            mock_config.return_value = mock_config_instance

            client = LLMClient()

            with (
                patch("audify.audiobook_creator.translate_sentence") as mock_translate,
                patch("audify.audiobook_creator.clean_text") as mock_clean,
            ):
                mock_translate.return_value = "Translated prompt"
                mock_clean.return_value = "Cleaned script"

                result = client.generate_audiobook_script("test chapter", "es")

                # Should translate the prompt
                mock_translate.assert_called_once()
                assert result == "Cleaned script"

    def test_generate_audiobook_script_reasoning_model(self):
        """Test script generation with reasoning model (contains 'think')."""
        with patch("audify.audiobook_creator.OllamaAPIConfig") as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.generate.return_value = (
                "<think>reasoning steps</think>Final output"
            )
            mock_config.return_value = mock_config_instance

            client = LLMClient()

            with patch("audify.audiobook_creator.clean_text") as mock_clean:
                mock_clean.return_value = "Cleaned final output"

                result = client.generate_audiobook_script("test chapter", None)

                mock_clean.assert_called_once_with("Final output")
                assert result == "Cleaned final output"

    def test_generate_audiobook_script_connection_error(self):
        """Test handling of connection errors."""
        with patch("audify.audiobook_creator.OllamaAPIConfig") as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.base_url = "http://localhost:11434"
            mock_config_instance.generate.side_effect = Exception("Connection refused")
            mock_config.return_value = mock_config_instance

            client = LLMClient()

            result = client.generate_audiobook_script("test chapter", None)

            assert "Could not connect to local LLM server" in result
            assert "http://localhost:11434" in result

    def test_generate_audiobook_script_connection_error_commercial(self):
        """Test handling of connection errors with commercial API."""
        with patch("audify.audiobook_creator.CommercialAPIConfig") as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.base_url = "https://api.example.com"
            mock_config_instance.generate.side_effect = Exception("Connection refused")
            mock_config.return_value = mock_config_instance

            client = LLMClient(model="api:deepseek/deepseek-chat")

            result = client.generate_audiobook_script("test chapter", None)

            assert "Could not connect to commercial API" in result
            assert "Please check your API key and internet connection" in result

    def test_generate_audiobook_script_timeout_error(self):
        """Test handling of timeout errors."""
        with patch("audify.audiobook_creator.OllamaAPIConfig") as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.generate.side_effect = Exception("timeout exceeded")
            mock_config.return_value = mock_config_instance

            client = LLMClient()

            result = client.generate_audiobook_script("test chapter", None)

            assert "Request to LLM timed out" in result

    def test_generate_audiobook_script_generic_error(self):
        """Test handling of generic errors."""
        with patch("audify.audiobook_creator.OllamaAPIConfig") as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.generate.side_effect = Exception("Some other error")
            mock_config.return_value = mock_config_instance

            client = LLMClient()

            result = client.generate_audiobook_script("test chapter", None)

            assert "Failed to generate script due to: Some other error" in result

    def test_generate_audiobook_script_with_translation(self):
        """Test audiobook script generation with language translation."""
        with patch("audify.audiobook_creator.OllamaAPIConfig") as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.generate.return_value = (
                "Generated audiobook script content"
            )
            mock_config_instance.base_url = "http://localhost:11434"
            mock_config.return_value = mock_config_instance

            client = LLMClient()

            with patch("audify.audiobook_creator.translate_sentence") as mock_translate:
                mock_translate.return_value = "Translated prompt"
                with patch("audify.audiobook_creator.clean_text") as mock_clean:
                    mock_clean.return_value = "Cleaned script content"

                    result = client.generate_audiobook_script("test chapter", "fr")

                    mock_translate.assert_called_once_with(
                        AUDIOBOOK_PROMPT,
                        model="magistral:24b",
                        src_lang="en",
                        tgt_lang="fr",
                        base_url="http://localhost:11434",
                    )
                    assert result == "Cleaned script content"


class TestAudiobookCreatorMethods:
    """Test individual methods of AudiobookCreator without complex initialization."""

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_clean_text_for_audiobook(self, mock_init):
        """Test _clean_text_for_audiobook method."""
        creator = AudiobookCreator.__new__(AudiobookCreator)

        test_text = """
        This is test content with [1] numbered references.
        It also has some http://example.com URLs.
        Figure 1 shows something and Table 2 has data.
        Smith et al. (2020) found results.

        References:
        [1] Some reference here
        Smith, J. (2020). Paper title.

        This should remain.
        """

        with patch("builtins.print"):  # Mock print statements
            cleaned = creator._clean_text_for_audiobook(test_text)

            # Check that references, citations, etc. are removed
            assert "[1]" not in cleaned
            assert "http://example.com" not in cleaned
            assert "Figure 1" not in cleaned
            assert "Table 2" not in cleaned
            assert "Smith et al. (2020)" not in cleaned

            # Check that main content remains
            assert "This is test content" in cleaned
            assert "This should remain" in cleaned

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_break_script_into_segments(self, mock_init):
        """Test _break_script_into_segments method."""
        creator = AudiobookCreator.__new__(AudiobookCreator)

        with patch("audify.audiobook_creator.break_text_into_sentences") as mock_break:
            mock_break.return_value = [
                "Short sentence.",
                "Another short sentence.",
                (
                    "This is a much longer sentence that should be its own segment "
                    "because it exceeds the character limit and would make a "
                    "combined segment too long for processing."
                ),
                "Final sentence.",
            ]

            result = creator._break_script_into_segments("Test script")

            # Should combine short sentences but keep long ones separate
            assert len(result) >= 2
            # Check that some sentences were combined
            combined_found = any(
                "Short sentence. Another short sentence." in segment
                for segment in result
            )
            assert combined_found

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_initialize_metadata_file(self, mock_init):
        """Test _initialize_metadata_file method."""
        creator = AudiobookCreator.__new__(AudiobookCreator)

        # Create temporary directory for testing
        temp_dir = Path(tempfile.mkdtemp())
        try:
            creator.audiobook_path = temp_dir
            creator._initialize_metadata_file()

            # Check that metadata file was created with correct content
            metadata_path = temp_dir / "chapters.txt"
            assert metadata_path.exists()

            content = metadata_path.read_text()
            assert ";FFMETADATA1" in content
            assert "major_brand=M4A" in content
            assert "encoder=Lavf61.7.100" in content
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_calculate_total_duration(self, mock_init):
        """Test _calculate_total_duration method."""
        creator = AudiobookCreator.__new__(AudiobookCreator)

        mock_files = [Path("file1.mp3"), Path("file2.mp3")]

        with patch(
            "audify.audiobook_creator.AudioProcessor.get_duration"
        ) as mock_duration:
            mock_duration.side_effect = [120.5, 95.2]  # durations in seconds

            result = creator._calculate_total_duration(mock_files)

            assert result == 215.7
            assert mock_duration.call_count == 2

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_calculate_total_duration_with_error(self, mock_init):
        """Test _calculate_total_duration handles errors gracefully."""
        creator = AudiobookCreator.__new__(AudiobookCreator)

        mock_files = [Path("file1.mp3"), Path("file2.mp3")]

        with patch(
            "audify.audiobook_creator.AudioProcessor.get_duration"
        ) as mock_duration:
            mock_duration.side_effect = [120.5, Exception("File error")]

            result = creator._calculate_total_duration(mock_files)

            assert result == 120.5  # Only the successful file counted

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_log_episode_metadata(self, mock_init):
        """Test _log_episode_metadata method."""
        creator = AudiobookCreator.__new__(AudiobookCreator)

        # Create temporary metadata file
        temp_dir = Path(tempfile.mkdtemp())
        try:
            creator.metadata_path = temp_dir / "chapters.txt"
            creator.metadata_path.write_text(";FFMETADATA1\n")

            result = creator._log_episode_metadata(1, 0, 120.5, "Test Chapter")

            # Should return end time in milliseconds
            assert result == 120500

            # Check file content
            content = creator.metadata_path.read_text()
            assert "[CHAPTER]" in content
            assert "START=0" in content
            assert "END=120500" in content
            assert "title=Test Chapter" in content
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestSplitTextIntoChunks:
    """Tests for AudiobookCreator._split_text_into_chunks."""

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_short_text_returned_as_single_chunk(self, mock_init):
        """Text shorter than max_words is returned unchanged as one chunk."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        text = " ".join(["word"] * 100)
        result = creator._split_text_into_chunks(text, max_words=2500)
        assert result == [text]

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_long_text_split_into_multiple_chunks(self, mock_init):
        """Text longer than max_words is split into multiple chunks."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        # Build text that is clearly over the limit
        text = " ".join([f"word{i}" for i in range(300)])
        result = creator._split_text_into_chunks(text, max_words=100)
        assert len(result) > 1
        # Reconstruct and verify no words were lost
        all_words = " ".join(result).split()
        assert len(all_words) == 300

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_chunk_size_respected(self, mock_init):
        """Each chunk must not exceed max_words words."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        text = " ".join([f"word{i}" for i in range(500)])
        max_words = 100
        result = creator._split_text_into_chunks(text, max_words=max_words)
        for chunk in result:
            assert len(chunk.split()) <= max_words

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_splits_at_paragraph_boundaries(self, mock_init):
        """Chunks respect paragraph (blank-line) boundaries when possible."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        para_a = " ".join([f"a{i}" for i in range(80)])
        para_b = " ".join([f"b{i}" for i in range(80)])
        text = f"{para_a}\n\n{para_b}"
        result = creator._split_text_into_chunks(text, max_words=100)
        # Both paragraphs fit within 100 words each; they should stay together
        # (80+80=160 > 100 so they must be in separate chunks)
        assert len(result) == 2
        assert result[0] == para_a
        assert result[1] == para_b

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_empty_text_returns_single_chunk(self, mock_init):
        """Empty or whitespace-only text returns a list with one element."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        result = creator._split_text_into_chunks("", max_words=100)
        assert len(result) == 1

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_no_words_lost_across_chunks(self, mock_init):
        """All words from the source appear in the combined chunks."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        words = [f"w{i}" for i in range(1000)]
        text = " ".join(words)
        result = creator._split_text_into_chunks(text, max_words=250)
        combined = " ".join(result).split()
        assert combined == words


class TestGenerateAudiobookScriptChunking:
    """Tests for the chunked LLM path inside generate_audiobook_script."""

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_single_chunk_calls_llm_once(self, mock_init):
        """Short chapters (≤ max words) call the LLM exactly once."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator._requires_llm = True
        creator._task_prompt = "prompt"
        creator._task_llm_params = {}
        creator.save_text = False
        creator.language = "en"
        creator.scripts_path = Path(tempfile.mkdtemp())
        creator.episodes_path = Path(tempfile.mkdtemp())

        mock_llm = MagicMock()
        mock_llm.generate_script.return_value = "script output"
        creator.llm_client = mock_llm

        # Reader mock for chapter title
        creator.reader = MagicMock()
        creator.reader.get_chapter_title.return_value = "Chapter 1"
        creator.chapter_titles = []

        # Use > 200 words so the LLM path is exercised (not the short-text bypass)
        short_text = " ".join([f"word{i}" for i in range(300)])
        result = creator.generate_audiobook_script(short_text, 1)

        assert mock_llm.generate_script.call_count == 1
        assert result == "script output"

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_long_chapter_calls_llm_per_chunk(self, mock_init):
        """Long chapters are split and the LLM is called once per chunk."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator._requires_llm = True
        creator._task_prompt = "prompt"
        creator._task_llm_params = {}
        creator.save_text = False
        creator.language = "en"
        creator.scripts_path = Path(tempfile.mkdtemp())
        creator.episodes_path = Path(tempfile.mkdtemp())

        mock_llm = MagicMock()
        mock_llm.generate_script.return_value = "chunk output"
        creator.llm_client = mock_llm

        creator.reader = MagicMock()
        creator.reader.get_chapter_title.return_value = "Long Chapter"
        creator.chapter_titles = []

        # 6 000 words → 3 chunks at default 2 500-word limit
        long_text = " ".join([f"word{i}" for i in range(6000)])

        with patch.object(
            creator,
            "_split_text_into_chunks",
            return_value=["chunk1", "chunk2", "chunk3"],
        ) as mock_split:
            result = creator.generate_audiobook_script(long_text, 1)

        mock_split.assert_called_once()
        assert mock_llm.generate_script.call_count == 3
        assert result == "chunk output chunk output chunk output"

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_combined_script_joins_chunks_with_space(self, mock_init):
        """Chunk outputs are joined with a single space."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator._requires_llm = True
        creator._task_prompt = "prompt"
        creator._task_llm_params = {}
        creator.save_text = False
        creator.language = "en"
        creator.scripts_path = Path(tempfile.mkdtemp())
        creator.episodes_path = Path(tempfile.mkdtemp())

        outputs = iter(["Part one.", "Part two.", "Part three."])
        mock_llm = MagicMock()
        mock_llm.generate_script.side_effect = lambda **kw: next(outputs)  # noqa: ARG005
        creator.llm_client = mock_llm

        creator.reader = MagicMock()
        creator.reader.get_chapter_title.return_value = "Ch"
        creator.chapter_titles = []

        long_text = " ".join([f"w{i}" for i in range(6000)])

        with patch.object(
            creator,
            "_split_text_into_chunks",
            return_value=["c1", "c2", "c3"],
        ):
            result = creator.generate_audiobook_script(long_text, 1)

        assert result == "Part one. Part two. Part three."


class TestAudiobookCreatorInitialization:
    """Test the AudiobookCreator initialization with different file types."""

    @patch("audify.readers.pdf.PdfReader")
    @patch("audify.readers.ebook.EpubReader")
    @patch("pathlib.Path.exists", return_value=True)
    @patch("pathlib.Path.mkdir")
    def test_init_with_epub_file(
        self, mock_mkdir, mock_exists, mock_epub_reader, mock_pdf_reader, test_epub_file
    ):
        """Test initialization with an EPUB file."""
        # Setup mocks
        mock_epub_instance = Mock()
        mock_epub_instance.get_language.return_value = "en"
        mock_epub_instance.title = "Test Book"
        mock_epub_instance.get_cover_image.return_value = None
        mock_epub_reader.return_value = mock_epub_instance

        with patch("audify.audiobook_creator.BaseSynthesizer.__init__"):
            # Create the AudiobookCreator with EPUB file
            creator = AudiobookCreator(
                path=str(test_epub_file), llm_model="test-model"
            )

            # Verify initialization
            assert creator.resolved_language == "en"
            assert creator.title == "Test Book"

    @patch("audify.readers.ebook.epub.read_epub")
    @patch("pathlib.Path.exists", return_value=True)
    @patch("pathlib.Path.mkdir")
    def test_init_epub_forwards_llm_config(
        self, mock_mkdir, mock_exists, mock_read_epub
    ):
        """Test that llm_config is forwarded to EpubReader."""
        mock_book = Mock()
        mock_book.title = "Test Book"
        mock_book.get_metadata.return_value = [("en", {})]
        mock_book.get_items.return_value = []
        mock_read_epub.return_value = mock_book
        mock_llm_config = Mock()

        with patch("audify.audiobook_creator.BaseSynthesizer.__init__"):
            creator = AudiobookCreator(
                path="test.epub",
                llm_model="test-model",
                llm_config=mock_llm_config,
            )
            assert creator.reader.llm_config is mock_llm_config

    @patch("audify.readers.pdf.PdfReader")
    @patch("audify.readers.ebook.EpubReader")
    @patch("pathlib.Path.exists", return_value=True)
    @patch("pathlib.Path.mkdir")
    def test_init_with_pdf_file(
        self, mock_mkdir, mock_exists, mock_epub_reader, mock_pdf_reader, test_pdf_file
    ):
        """Test initialization with a PDF file."""
        # Setup mocks
        mock_pdf_instance = Mock()
        mock_pdf_reader.return_value = mock_pdf_instance

        with patch("audify.audiobook_creator.BaseSynthesizer.__init__"):
            # Create the AudiobookCreator with PDF file
            creator = AudiobookCreator(path=str(test_pdf_file), llm_model="test-model")

            # Verify initialization
            assert creator.resolved_language == "en"  # Default for PDF
            assert creator.title == "test"  # filename without extension

    @patch("audify.readers.ebook.EpubReader")
    @patch("pathlib.Path.exists", return_value=True)
    @patch("pathlib.Path.mkdir")
    def test_init_with_optional_parameters(
        self, mock_mkdir, mock_exists, mock_epub_reader, test_epub_file
    ):
        """Test initialization with all optional parameters."""
        # Setup mocks
        mock_epub_instance = Mock()
        mock_epub_instance.get_language.return_value = "en"
        mock_epub_instance.title = "Test Book"
        mock_epub_instance.get_cover_image.return_value = None
        mock_epub_reader.return_value = mock_epub_instance

        with patch("audify.audiobook_creator.BaseSynthesizer.__init__"):
            # Create the AudiobookCreator with all parameters
            creator = AudiobookCreator(
                path=str(test_epub_file),
                language="es",
                voice="custom-voice",
                translate="fr",
                max_chapters=5,
                confirm=False,
                llm_model="test-model",
            )

            # Verify all attributes are set
            assert creator.resolved_language == "es"  # Override detected
            assert creator.max_chapters == 5
            assert not creator.confirm

    def test_init_with_unsupported_file_raises_error(self):
        """Test initialization with an unsupported file type raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported file format: .txt"):
            AudiobookCreator(path="test.txt", llm_model="test-model")

    @patch("audify.audiobook_creator.EpubReader")
    @patch("pathlib.Path.exists", return_value=True)
    @patch("pathlib.Path.mkdir")
    def test_init_with_no_language_raises_error(
        self, mock_mkdir, mock_exists, mock_epub_reader
    ):
        """Test initialization raises error when no language is detected."""
        # Setup mocks
        mock_epub_instance = Mock(spec=EpubReader)
        mock_epub_instance.get_language.return_value = None
        mock_epub_instance.title = "Test Book"
        mock_epub_instance.get_cover_image.return_value = None
        mock_epub_reader.return_value = mock_epub_instance

        with patch("audify.audiobook_creator.BaseSynthesizer.__init__"):
            with pytest.raises(
                ValueError, match="Language must be provided or detectable"
            ):
                AudiobookCreator(path="test.epub", llm_model="test-model")


class TestAudiobookCreatorSetupPaths:
    """Test the _setup_paths method."""

    def test_non_latin_inputs_get_separate_work_and_m4b_paths(
        self, tmp_path, test_epub_file
    ):
        output = tmp_path / "out"
        book = tmp_path / "三体.epub"
        shutil.copyfile(test_epub_file, book)
        directory = tmp_path / "東京物語"
        directory.mkdir()

        with patch("audify.text_to_speech.BaseSynthesizer.__init__", return_value=None):
            single = AudiobookCreator(path=book, output_dir=output)
            batch = DirectoryAudiobookCreator(
                directory_path=directory, output_dir=output
            )

        for creator, name in ((single, "三体"), (batch, "東京物語")):
            work = output.resolve() / name
            assert creator.audiobook_path == work
            assert (work / "scripts").is_dir()
            (work / "episodes" / "episode_001.mp3").touch()
            with (
                patch.object(creator, "_calculate_total_duration", return_value=1),
                patch.object(creator, "_initialize_metadata_file"),
                patch.object(creator, "_create_single_m4b"),
            ):
                creator.create_m4b()
            assert creator.final_m4b_path == work / f"{name}.m4b"

    @pytest.mark.parametrize(
        "titles",
        [
            # Devanagari vowel signs and Thai vowel marks are combining marks:
            # the titles in each group differ only in them.
            ("दान", "दिन", "दीन"),
            ("กิน", "กัน"),
        ],
    )
    def test_titles_that_differ_only_in_marks_get_separate_work_folders(
        self, tmp_path, test_epub_file, titles
    ):
        output = tmp_path / "out"
        with patch("audify.text_to_speech.BaseSynthesizer.__init__", return_value=None):
            for title in titles:
                book = tmp_path / f"{title}.epub"
                shutil.copyfile(test_epub_file, book)
                directory = tmp_path / "dirs" / title
                directory.mkdir(parents=True)
                single = AudiobookCreator(path=book, output_dir=output / "single")
                batch = DirectoryAudiobookCreator(
                    directory_path=directory, output_dir=output / "batch"
                )
                assert single.audiobook_path.name == title
                assert batch.audiobook_path.name == title

    @patch("pathlib.Path.mkdir")
    @patch("pathlib.Path.exists", return_value=False)
    def test_setup_paths_creates_directories(self, mock_exists, mock_mkdir):
        """Test that _setup_paths creates all necessary directories."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.output_base_dir = Path("/fake/output")

        creator._setup_paths(Path("test_file"))

        # Verify that mkdir was called to create directories
        assert mock_mkdir.call_count >= 1

    @patch("pathlib.Path.mkdir")
    @patch("pathlib.Path.exists", return_value=True)
    def test_setup_paths_skips_existing_directories(self, mock_exists, mock_mkdir):
        """Test that _setup_paths doesn't create existing directories."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.output_base_dir = Path("/fake/output")

        creator._setup_paths(Path("test_file"))

        # Should still create the audiobook-specific directories
        assert mock_mkdir.call_count >= 1


class TestAudiobookCreatorSynthesizeEpisode:
    """Test the synthesize_episode method."""

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_synthesize_episode_existing_mp3(self, mock_exists, mock_init):
        """Test synthesize_episode when MP3 already exists."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")

        # Mock exists to return True for MP3 file
        mock_exists.return_value = True

        result = creator.synthesize_episode("Script text", 1)
        expected_path = creator.episodes_path / "episode_001.mp3"
        assert result == expected_path

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_synthesize_episode_empty_script(self, mock_exists, mock_init):
        """Test synthesize_episode with empty script."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")

        # Mock exists to return False for MP3 file
        mock_exists.return_value = False

        result = creator.synthesize_episode("", 1)
        expected_path = creator.episodes_path / "episode_001.mp3"
        assert result == expected_path

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_synthesize_episode_no_sentences(self, mock_exists, mock_init):
        """Test synthesize_episode when no sentences are extracted."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")

        # Mock exists to return False for MP3 file
        mock_exists.return_value = False

        with patch.object(creator, "_break_script_into_segments", return_value=[]):
            result = creator.synthesize_episode("Script", 1)
            expected_path = creator.episodes_path / "episode_001.mp3"
            assert result == expected_path

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_synthesize_episode_basic(self, mock_exists, mock_init):
        """Test basic episode synthesis."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")
        creator.translate = None

        mp3_path = creator.episodes_path / "episode_001.mp3"
        wav_path = creator.episodes_path / "episode_001.wav"
        sentences = ["First sentence.", "Second sentence."]

        # Mock exists to return False for MP3 file
        mock_exists.return_value = False

        with (
            patch.object(
                creator, "_break_script_into_segments", return_value=sentences
            ),
            patch.object(creator, "_synthesize_sentences") as mock_synth,
            patch.object(
                creator, "_convert_to_mp3", return_value=mp3_path
            ) as mock_convert,
        ):
            result = creator.synthesize_episode("Script text", 1)

            assert result == mp3_path
            mock_synth.assert_called_once_with(
                sentences, wav_path, max_text_length=None
            )
            mock_convert.assert_called_once_with(wav_path)

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_synthesize_episode_announces_title(self, mock_exists, mock_init):
        """A provided title is announced before the episode audio."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")
        creator.translate = None

        mp3_path = creator.episodes_path / "episode_001.mp3"
        wav_path = creator.episodes_path / "episode_001.wav"
        sentences = ["First sentence."]

        mock_exists.return_value = False

        with (
            patch.object(
                creator, "_break_script_into_segments", return_value=sentences
            ),
            patch.object(creator, "_synthesize_sentences"),
            patch.object(
                creator, "_prepend_title_announcement"
            ) as mock_announce,
            patch.object(creator, "_convert_to_mp3", return_value=mp3_path),
        ):
            result = creator.synthesize_episode(
                "Script text", 1, title="Chapter One"
            )

            assert result == mp3_path
            # No title translator was built, so the helper still translates.
            mock_announce.assert_called_once_with(
                "Chapter One", wav_path, translate_title=True
            )

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_synthesize_episode_no_title_by_default(self, mock_exists, mock_init):
        """Without a title the announcement helper receives None (a no-op)."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")
        creator.translate = None

        mp3_path = creator.episodes_path / "episode_001.mp3"
        wav_path = creator.episodes_path / "episode_001.wav"

        mock_exists.return_value = False

        with (
            patch.object(
                creator,
                "_break_script_into_segments",
                return_value=["First sentence."],
            ),
            patch.object(creator, "_synthesize_sentences"),
            patch.object(
                creator, "_prepend_title_announcement"
            ) as mock_announce,
            patch.object(creator, "_convert_to_mp3", return_value=mp3_path),
        ):
            creator.synthesize_episode("Script text", 1)

            mock_announce.assert_called_once_with(
                None, wav_path, translate_title=True
            )

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_synthesize_episode_with_translation(self, mock_exists, mock_init):
        """Test episode synthesis with translation."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")
        creator.translate = "es"
        creator.language = "en"
        creator.llm_model = None
        creator.llm_base_url = None

        mp3_path = creator.episodes_path / "episode_001.mp3"
        wav_path = creator.episodes_path / "episode_001.wav"
        sentences = ["First sentence.", "Second sentence."]

        # Mock exists to return False for MP3 file
        mock_exists.return_value = False

        def mock_translate(sentence, **kwargs):
            if sentence == "First sentence.":
                return "Primera oración."
            elif sentence == "Second sentence.":
                return "Segunda oración."
            return sentence

        with (
            patch.object(
                creator, "_break_script_into_segments", return_value=sentences
            ),
            patch(
                "audify.audiobook_creator.translate_sentence",
                side_effect=mock_translate,
            ),
            patch("rich.progress.track", side_effect=lambda x, **kwargs: x),
            patch.object(creator, "_synthesize_sentences") as mock_synth,
            patch.object(creator, "_convert_to_mp3", return_value=mp3_path),
        ):
            result = creator.synthesize_episode("Script text", 1)

            assert result == mp3_path
            # Should call with translated sentences
            expected_translated = ["Primera oración.", "Segunda oración."]
            mock_synth.assert_called_once_with(
                expected_translated, wav_path, max_text_length=None
            )

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_synthesize_episode_translation_error(self, mock_exists, mock_init):
        """Test episode synthesis with translation error."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")
        creator.translate = "es"
        creator.language = "en"
        creator.llm_model = None
        creator.llm_base_url = None

        mp3_path = creator.episodes_path / "episode_001.mp3"
        wav_path = creator.episodes_path / "episode_001.wav"
        sentences = ["First sentence.", "Second sentence."]

        # Mock exists to return False for MP3 file
        mock_exists.return_value = False

        with (
            patch.object(
                creator, "_break_script_into_segments", return_value=sentences
            ),
            patch(
                "audify.audiobook_creator.translate_sentence",
                side_effect=Exception("Translation error"),
            ),
            patch("rich.progress.track", side_effect=lambda x, **kwargs: x),
            patch.object(creator, "_synthesize_sentences") as mock_synth,
            patch.object(creator, "_convert_to_mp3", return_value=mp3_path),
        ):
            result = creator.synthesize_episode("Script text", 1)

            # Should use original sentences when translation fails
            assert result == mp3_path
            mock_synth.assert_called_once_with(
                sentences, wav_path, max_text_length=None
            )


class TestAudiobookCreatorCreateSeries:
    """Test the create_audiobook_series method."""

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_create_audiobook_series_epub_with_confirmation(
        self, mock_exists, mock_init
    ):
        """Test create_audiobook_series with EPUB reader and user confirmation."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.confirm = True
        creator.max_chapters = None
        creator.chapter_selection = None
        creator.source_chapter_numbers = None
        creator.translate = None
        creator.resolved_language = "en"
        creator.scripts_path = Path("/fake/scripts")
        creator.warn_stop = False
        creator.audiobook_path = Path("/fake/audiobook")
        creator.file_name = Path("test_epub")

        # Mock EPUB reader
        mock_reader = Mock(spec=EpubReader)
        mock_reader.get_chapters.return_value = [
            "Chapter 1 content",
            "Chapter 2 content",
        ]
        mock_reader.get_chapter_title.return_value = "Chapter Title"
        creator.reader = mock_reader

        # Mock Path.exists to return True for episodes
        mock_exists.return_value = True

        with (
            patch("builtins.input", return_value="y"),
            patch("rich.progress.track", side_effect=lambda x, **kwargs: x),
            patch.object(
                creator, "generate_audiobook_script", return_value="Script content"
            ),
            patch.object(creator, "synthesize_episode") as mock_synth,
            patch.object(creator, "create_m4b") as mock_m4b,
        ):
            # Mock episode paths
            episode1_path = Path("/fake/episode_001.mp3")
            episode2_path = Path("/fake/episode_002.mp3")
            mock_synth.side_effect = [episode1_path, episode2_path]

            result = creator.create_audiobook_series()

            assert len(result) == 2
            assert result == [episode1_path, episode2_path]
            mock_m4b.assert_called_once()

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_create_audiobook_series_pdf_no_confirmation(self, mock_exists, mock_init):
        """Test create_audiobook_series with PDF reader and no confirmation."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.confirm = False
        creator.max_chapters = None
        creator.chapter_selection = None
        creator.source_chapter_numbers = None
        creator.translate = None
        creator.resolved_language = "en"
        creator.scripts_path = Path("/fake/scripts")
        creator.warn_stop = False
        creator.audiobook_path = Path("/fake/audiobook")
        creator.file_name = Path("test_pdf")

        # Mock PDF reader
        mock_reader = Mock()
        mock_reader.cleaned_text = "PDF content for episode"
        creator.reader = mock_reader

        # Mock Path.exists to return True for episodes
        mock_exists.return_value = True

        with (
            patch("rich.progress.track", side_effect=lambda x, **kwargs: x),
            patch.object(
                creator, "generate_audiobook_script", return_value="Script content"
            ),
            patch.object(creator, "synthesize_episode") as mock_synth,
            patch.object(creator, "create_m4b") as mock_m4b,
        ):
            episode_path = Path("/fake/episode_001.mp3")
            mock_synth.return_value = episode_path

            result = creator.create_audiobook_series()

            assert len(result) == 1
            assert result == [episode_path]
            mock_m4b.assert_called_once()

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_create_audiobook_series_user_cancels(self, mock_init):
        """Test create_audiobook_series when user cancels."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.confirm = True
        creator.max_chapters = None
        creator.chapter_selection = None
        creator.source_chapter_numbers = None

        mock_reader = Mock(spec=EpubReader)
        mock_reader.get_chapters.return_value = ["Chapter 1 content"]
        creator.reader = mock_reader

        with patch("builtins.input", return_value="n"):
            result = creator.create_audiobook_series()
            assert result == []

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_create_audiobook_series_with_max_chapters(self, mock_exists, mock_init):
        """Test create_audiobook_series with max_chapters limit."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.confirm = True  # Force script generation instead of loading
        creator.max_chapters = 2
        creator.chapter_selection = None
        creator.source_chapter_numbers = None
        creator.translate = None
        creator.resolved_language = "en"
        creator.chapter_titles = []
        creator.scripts_path = Path("/fake/scripts")
        creator.episodes_path = Path("/fake/episodes")
        creator.warn_stop = False
        creator.audiobook_path = Path("/fake/audiobook")
        creator.file_name = Path("test_max_chapters")

        mock_reader = Mock(spec=EpubReader)
        mock_reader.get_chapters.return_value = ["Ch1", "Ch2", "Ch3", "Ch4"]
        creator.reader = mock_reader

        with (
            patch("tqdm.tqdm", side_effect=lambda x, **kwargs: x),
            patch.object(creator, "generate_audiobook_script", return_value="Script"),
            patch.object(creator, "synthesize_episode") as mock_synth,
            patch.object(creator, "create_m4b") as _,
            patch("builtins.input", return_value="y"),
        ):
            episode1_path = Path("/fake/episode_001.mp3")
            episode2_path = Path("/fake/episode_002.mp3")
            mock_synth.side_effect = [episode1_path, episode2_path]

            # Mock Path.exists to return True for episodes
            mock_exists.return_value = True

            result = creator.create_audiobook_series()

            # Should only process first 2 chapters due to max_chapters=2
            assert len(result) == 2
            assert mock_synth.call_count == 2

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_create_audiobook_series_with_error(self, mock_exists, mock_init):
        """Test create_audiobook_series with episode generation error."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.confirm = False
        creator.max_chapters = None
        creator.chapter_selection = None
        creator.source_chapter_numbers = None
        creator.translate = None
        creator.resolved_language = "en"
        creator.chapter_titles = []
        creator.scripts_path = Path("/fake/scripts")
        creator.episodes_path = Path("/fake/episodes")
        creator.warn_stop = False
        creator.audiobook_path = Path("/fake/audiobook")
        creator.file_name = Path("test_error")

        mock_reader = Mock(spec=EpubReader)
        mock_reader.get_chapters.return_value = ["Chapter 1", "Chapter 2"]
        creator.reader = mock_reader

        with (
            patch("tqdm.tqdm", side_effect=lambda x, **kwargs: x),
            patch.object(
                creator,
                "generate_audiobook_script",
                side_effect=[Exception("Script error"), "Script content"],
            ),
            patch.object(creator, "synthesize_episode") as mock_synth,
            patch.object(creator, "create_m4b") as mock_m4b,
        ):
            episode_path = Path("/fake/episode_002.mp3")
            mock_synth.return_value = episode_path

            # Mock Path.exists to return True for episodes
            mock_exists.return_value = True

            result = creator.create_audiobook_series()

            # Should only have 1 episode due to error in first episode
            assert len(result) == 1
            assert result == [episode_path]
            mock_m4b.assert_called_once()

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.exists")
    def test_create_audiobook_series_no_episodes_created(self, mock_exists, mock_init):
        """Test create_audiobook_series when no episodes are successfully created."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.confirm = False
        creator.max_chapters = None
        creator.chapter_selection = None
        creator.source_chapter_numbers = None
        creator.translate = None
        creator.resolved_language = "en"
        creator.chapter_titles = []
        creator.scripts_path = Path("/fake/scripts")
        creator.episodes_path = Path("/fake/episodes")
        creator.warn_stop = False
        creator.audiobook_path = Path("/fake/audiobook")
        creator.file_name = Path("test_no_episodes")

        mock_reader = Mock(spec=EpubReader)
        mock_reader.get_chapters.return_value = ["Chapter 1"]
        creator.reader = mock_reader

        with (
            patch("tqdm.tqdm", side_effect=lambda x, **kwargs: x),
            patch.object(creator, "generate_audiobook_script", return_value="Script"),
            patch.object(creator, "synthesize_episode") as mock_synth,
            patch.object(creator, "create_m4b") as mock_m4b,
        ):
            episode_path = Path("/fake/episode_001.mp3")
            mock_synth.return_value = episode_path

            # Mock episode doesn't exist
            mock_exists.return_value = False

            result = creator.create_audiobook_series()

            assert result == []
            # Should not call create_m4b if no episodes created
            mock_m4b.assert_not_called()


class TestAudiobookCreatorGenerateScript:
    """Test the generate_audiobook_script method."""

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_generate_audiobook_script_basic(self, mock_init):
        """Test basic audiobook script generation."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.scripts_path = Path("/fake/scripts")
        creator.episodes_path = Path("/fake/episodes")
        creator.confirm = True
        creator.save_text = False
        creator.translate = None
        creator.title = "Test Book"
        creator.chapter_titles = []
        creator._task_prompt = "test prompt"
        creator._task_llm_params = {}
        creator._requires_llm = True

        # Mock the reader and llm_client
        mock_reader = Mock()
        mock_reader.get_chapter_title.return_value = "Chapter Title"
        mock_path = Mock()
        mock_path.stem = "Chapter Title"
        mock_reader.path = mock_path
        creator.reader = mock_reader

        mock_llm_client = Mock()
        mock_llm_client.generate_script.return_value = "Generated script"
        creator.llm_client = mock_llm_client

        long_cleaned_text = "This is cleaned text " * 50  # 250 words
        with (
            patch.object(
                creator, "_clean_text_for_audiobook", return_value=long_cleaned_text
            ),
            patch("audify.audiobook_creator.isinstance", return_value=True),
        ):
            result = creator.generate_audiobook_script("Chapter text", 1, language="en")

            assert result == "Generated script"
            assert "Chapter Title" in creator.chapter_titles
            mock_llm_client.generate_script.assert_called_once()

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_generate_audiobook_script_empty_text(self, mock_init):
        """Test audiobook script generation with empty text."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.scripts_path = Path("/fake/scripts")
        creator.episodes_path = Path("/fake/episodes")
        creator.confirm = True
        creator.save_text = False
        creator.chapter_titles = []

        result = creator.generate_audiobook_script("", 1)

        assert result == "This chapter contains no readable text content."

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_generate_audiobook_script_short_text(self, mock_init):
        """Test audiobook script generation with very short text."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.scripts_path = Path("/fake/scripts")
        creator.episodes_path = Path("/fake/episodes")
        creator.confirm = True
        creator.save_text = False
        creator.translate = None
        creator.title = "Test Book"
        creator.chapter_titles = []
        creator._requires_llm = True

        # Mock the reader with proper attributes
        mock_reader = Mock()
        mock_reader.get_chapter_title.return_value = "Short Chapter"
        mock_path = Mock()
        mock_path.stem = "Short Chapter"
        mock_reader.path = mock_path
        creator.reader = mock_reader

        short_text = "Very short text."

        with patch.object(
            creator, "_clean_text_for_audiobook", return_value=short_text
        ):
            result = creator.generate_audiobook_script(short_text, 1, language="en")

            # Should return original text for very short content
            assert result == short_text
            assert "Short Chapter" in creator.chapter_titles

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_generate_audiobook_script_with_existing_script(self, mock_init):
        """Test script generation when script file already exists."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        # Mock scripts_path to return a mock for script file with exists=True
        mock_script_file = MagicMock()
        mock_script_file.exists.return_value = True
        mock_scripts_path = MagicMock()
        mock_scripts_path.__truediv__.return_value = mock_script_file
        creator.scripts_path = mock_scripts_path
        # Mock episodes_path to return a mock for mp3 file with exists=False
        mock_mp3_file = MagicMock()
        mock_mp3_file.exists.return_value = False
        mock_episodes_path = MagicMock()
        mock_episodes_path.__truediv__.return_value = mock_mp3_file
        creator.episodes_path = mock_episodes_path
        creator.confirm = False  # Don't overwrite existing
        creator.save_text = False
        creator.chapter_titles = []
        mock_reader = MagicMock()
        mock_reader.get_chapter_title.return_value = "Chapter Title"
        mock_path = MagicMock()
        mock_path.stem = "Chapter Title"
        mock_reader.path = mock_path
        creator.reader = mock_reader

        with patch("builtins.open", mock_open(read_data="Existing script content")):
            result = creator.generate_audiobook_script("Chapter text", 1, language="en")

            assert result == "Existing script content"
            assert creator.chapter_titles == ["Chapter Title"]

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_generate_audiobook_script_with_translation(self, mock_init):
        """Test script generation with translation enabled."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.scripts_path = Path("/fake/scripts")
        creator.episodes_path = Path("/fake/episodes")
        creator.confirm = True
        creator.save_text = False
        creator.translate = "es"
        creator.resolved_language = "es"
        creator.title = "Test Book"
        creator.chapter_titles = []
        creator._task_prompt = "test prompt"
        creator._task_llm_params = {}
        creator.llm_model = None
        creator.llm_base_url = None
        creator._requires_llm = True

        # Mock the reader and llm_client
        mock_reader = Mock()
        mock_reader.get_chapter_title.return_value = "Capítulo"
        creator.reader = mock_reader

        mock_llm_client = Mock()
        mock_llm_client.generate_script.return_value = "Script traducido"
        creator.llm_client = mock_llm_client

        long_text = "Long enough text " * 70  # 210 words > 200
        with (
            patch.object(creator, "_clean_text_for_audiobook", return_value=long_text),
            patch(
                "audify.translate.translate_sentence", return_value="Translated prompt"
            ),
            patch("audify.audiobook_creator.isinstance", return_value=True),
        ):
            result = creator.generate_audiobook_script("Chapter text", 1, language="es")

            assert result == "Script traducido"
            # Verify the LLM was called with correct parameters
            mock_llm_client.generate_script.assert_called_once()
            call_kwargs = mock_llm_client.generate_script.call_args.kwargs
            assert call_kwargs["language"] == "es"
            assert long_text in call_kwargs["text"]

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_generate_audiobook_script_save_text(self, mock_init):
        """Test script generation with text saving enabled."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.scripts_path = Path("/fake/scripts")
        creator.episodes_path = Path("/fake/episodes")
        creator.confirm = True
        creator.save_text = True
        creator.translate = None
        creator.title = "Test Book"
        creator.chapter_titles = []
        creator._task_prompt = "test prompt"
        creator._task_llm_params = {}
        creator._requires_llm = True

        # Mock the reader and llm_client
        mock_reader = Mock()
        mock_reader.get_chapter_title.return_value = "Chapter Title"
        creator.reader = mock_reader

        mock_llm_client = Mock()
        mock_llm_client.generate_script.return_value = "Generated script"
        creator.llm_client = mock_llm_client
        creator.language = "en"

        long_text = "Long enough text " * 70  # 210 words > 200
        with (
            patch.object(creator, "_clean_text_for_audiobook", return_value=long_text),
            patch("builtins.open", mock_open()) as mock_file,
            patch("audify.audiobook_creator.isinstance", return_value=True),
        ):
            result = creator.generate_audiobook_script("Chapter text", 1, language="en")

            assert result == "Generated script"
            # Verify files were written (script and original text)
            assert mock_file.call_count == 2


class TestAudiobookCreatorM4BCreation:
    """Test M4B creation functionality."""

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_build_ffmpeg_command_with_cover(self, mock_init):
        """Test FFmpeg command building with cover image (via m4b_builder)."""
        from audify.utils.m4b_builder import build_ffmpeg_command

        temp_m4b_path = Path("/fake/temp.m4b")
        metadata_path = Path("/fake/metadata.txt")
        final_m4b_path = Path("/fake/final.m4b")
        cover_image_path = Path("/fake/cover.jpg")

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("tempfile.NamedTemporaryFile") as mock_temp,
            patch("shutil.copy") as mock_copy,
        ):
            mock_temp_file = Mock()
            mock_temp_file.name = "/tmp/cover_temp.jpg"
            mock_temp.return_value = mock_temp_file

            command, cover_temp_file = build_ffmpeg_command(
                temp_m4b_path, metadata_path, final_m4b_path, cover_image_path
            )

            # Verify command structure
            assert "ffmpeg" in command
            assert str(temp_m4b_path) in command
            assert str(metadata_path) in command
            assert "-map" in command
            assert "0:a" in command
            assert "2:v" in command
            assert "-disposition:v" in command
            assert "attached_pic" in command

            # Verify cover handling
            assert cover_temp_file == mock_temp_file
            mock_copy.assert_called_once()

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_build_ffmpeg_command_without_cover(self, mock_init):
        """Test FFmpeg command building without cover image (via m4b_builder)."""
        from audify.utils.m4b_builder import build_ffmpeg_command

        temp_m4b_path = Path("/fake/temp.m4b")
        metadata_path = Path("/fake/metadata.txt")
        final_m4b_path = Path("/fake/final.m4b")

        with patch("pathlib.Path.exists", return_value=False):
            command, cover_temp_file = build_ffmpeg_command(
                temp_m4b_path, metadata_path, final_m4b_path, cover_image=None
            )

            # Verify command structure without cover
            assert "ffmpeg" in command
            assert str(temp_m4b_path) in command
            assert str(metadata_path) in command
            assert "-map" in command
            assert "0:a" in command
            assert "2:v" not in command  # No video mapping without cover

            # No cover temp file
            assert cover_temp_file is None

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.glob")
    def test_create_m4b_no_episodes(self, mock_glob, mock_init):
        """Test create_m4b with no episode files."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")
        creator.audiobook_path = Path("/fake/audiobook")
        creator.file_name = "test"

        # No episode files found
        mock_glob.return_value = []

        result = creator.create_m4b()

        # Should return early with no episodes
        assert result is None

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.glob")
    def test_create_m4b_success(self, mock_glob, mock_init):
        """Test successful M4B creation."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")
        creator.audiobook_path = Path("/fake/audiobook")
        creator.file_name = "test"
        creator.m4b_outputs = []

        # Mock episode files
        episode_files = [Path("/fake/episode_001.mp3"), Path("/fake/episode_002.mp3")]
        mock_glob.return_value = episode_files

        with (
            patch.object(creator, "_initialize_metadata_file") as mock_init_meta,
            patch.object(creator, "_calculate_total_duration", return_value=3600.0),
            patch.object(creator, "_create_single_m4b") as mock_create,
        ):
            creator.create_m4b()

            # Verify paths are set up
            assert creator.temp_m4b_path == Path("/fake/audiobook/test.tmp.m4b")
            assert creator.final_m4b_path == Path("/fake/audiobook/test.m4b")

            # Verify methods were called
            mock_init_meta.assert_called_once()
            mock_create.assert_called_once_with(episode_files)

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    @patch("pathlib.Path.glob")
    def test_create_m4b_with_splitting(self, mock_glob, mock_init):
        """Test create_m4b with duration >14 hours triggers splitting."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.episodes_path = Path("/fake/episodes")
        creator.audiobook_path = Path("/fake/audiobook")
        creator.file_name = "test"
        creator.cover_image_path = None
        creator.chapter_titles = ["Chapter 1", "Chapter 2", "Chapter 3", "Chapter 4"]

        # Mock episode files (4 episodes)
        episode_files = [
            Path("/fake/episode_001.mp3"),
            Path("/fake/episode_002.mp3"),
            Path("/fake/episode_003.mp3"),
            Path("/fake/episode_004.mp3"),
        ]
        mock_glob.return_value = episode_files

        # Mock chunks: split into 2 chunks of 2 episodes each
        chunk1 = episode_files[:2]
        chunk2 = episode_files[2:]

        with (
            patch.object(creator, "_calculate_total_duration") as mock_calc_duration,
            patch.object(
                creator, "_split_episodes_by_duration", return_value=[chunk1, chunk2]
            ),
            patch.object(creator, "_create_temp_m4b_for_chunk") as mock_create_temp,
            patch.object(creator, "_create_metadata_for_chunk") as mock_create_meta,
            patch("audify.audiobook_creator.assemble_m4b") as mock_assemble,
            patch("pathlib.Path.exists", return_value=True),  # Make temp paths exist
        ):
            # Mock calculate_total_duration to return 16 hours for total
            # (above the 14h threshold), 8 hours per chunk.
            mock_calc_duration.side_effect = [
                16 * 3600,  # total duration
                8 * 3600,  # chunk1 duration
                8 * 3600,  # chunk2 duration
            ]

            # Mock temporary M4B paths
            temp_path1 = Path("/fake/audiobook/test_part1.tmp.m4b")
            temp_path2 = Path("/fake/audiobook/test_part2.tmp.m4b")
            mock_create_temp.side_effect = [temp_path1, temp_path2]

            # Mock metadata paths
            meta_path1 = Path("/fake/audiobook/chapters_part1.txt")
            meta_path2 = Path("/fake/audiobook/chapters_part2.txt")
            mock_create_meta.side_effect = [meta_path1, meta_path2]

            creator.create_m4b()

            # Verify splitting was triggered - first call with all episodes
            mock_calc_duration.assert_any_call(episode_files)
            creator._split_episodes_by_duration.assert_called_once_with(
                episode_files, max_hours=14.0
            )

            # Verify chunk processing
            assert mock_create_temp.call_count == 2
            mock_create_temp.assert_any_call(chunk1, 0)
            mock_create_temp.assert_any_call(chunk2, 1)

            assert mock_create_meta.call_count == 2
            mock_create_meta.assert_any_call(chunk1, 0)
            mock_create_meta.assert_any_call(chunk2, 1)

            # Verify assemble_m4b calls
            assert mock_assemble.call_count == 2
            mock_assemble.assert_any_call(
                temp_path1, meta_path1, Path("/fake/audiobook/test_part1.m4b"), None
            )
            mock_assemble.assert_any_call(
                temp_path2, meta_path2, Path("/fake/audiobook/test_part2.m4b"), None
            )

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_create_single_m4b_empty_audio(self, mock_init):
        """Test _create_single_m4b with empty audio."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.temp_m4b_path = Path("/fake/temp.m4b")
        creator.chapter_titles = []

        episode_files = [Path("/fake/episode_001.mp3")]

        with (
            patch("pathlib.Path.exists", return_value=False),
            patch("audify.audiobook_creator.AudioSegment") as mock_audio_seg,
            patch(
                "audify.audiobook_creator.track", side_effect=lambda x, **kwargs: x
            ),
        ):
            # Mock empty audio
            mock_empty = Mock()
            mock_empty.__len__ = Mock(return_value=0)
            mock_audio_seg.empty.return_value = mock_empty
            mock_audio_seg.from_mp3.side_effect = lambda x: Mock(
                __len__=Mock(return_value=1000)
            )

            result = creator._create_single_m4b(episode_files)

            # Should return early with empty audio
            assert result is None

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_create_single_m4b_success(self, mock_init):
        """Test successful _create_single_m4b creation."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.temp_m4b_path = Path("/fake/temp.m4b")
        creator.metadata_path = Path("/fake/metadata.txt")
        creator.final_m4b_path = Path("/fake/final.m4b")
        creator.chapter_titles = ["Chapter 1", "Chapter 2"]
        creator.cover_image_path = None

        episode_files = [Path("/fake/episode_001.mp3"), Path("/fake/episode_002.mp3")]

        with (
            patch("pathlib.Path.exists", return_value=False),
            patch("audify.audiobook_creator.AudioSegment") as mock_audio_seg,
            patch(
                "audify.audiobook_creator.track", side_effect=lambda x, **kwargs: x
            ),
            patch.object(creator, "_log_episode_metadata", side_effect=[1000, 2000]),
            patch("audify.audiobook_creator.assemble_m4b") as mock_assemble,
            patch("pathlib.Path.unlink"),
        ):
            # Mock audio segments
            mock_combined = Mock()
            mock_combined.__len__ = Mock(return_value=5000)  # Non-empty
            mock_combined.__add__ = Mock(return_value=mock_combined)
            mock_combined.export = Mock()
            mock_audio_seg.empty.return_value = mock_combined

            mock_episode_audio = Mock()
            mock_episode_audio.__len__ = Mock(return_value=2500)
            mock_audio_seg.from_mp3.return_value = mock_episode_audio

            creator._create_single_m4b(episode_files)

            # Verify audio processing
            assert mock_audio_seg.from_mp3.call_count == 2
            mock_combined.export.assert_called_once()

            # Verify assemble_m4b was called for FFmpeg step
            mock_assemble.assert_called_once()

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_create_single_m4b_decode_error(self, mock_init):
        """Test _create_single_m4b with decode error."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.temp_m4b_path = Path("/fake/temp.m4b")
        creator.chapter_titles = []

        episode_files = [Path("/fake/episode_001.mp3")]

        with (
            patch("pathlib.Path.exists", return_value=False),
            patch("audify.audiobook_creator.AudioSegment") as mock_audio_seg,
            patch(
                "audify.audiobook_creator.track", side_effect=lambda x, **kwargs: x
            ),
        ):
            # Mock CouldntDecodeError
            from pydub.exceptions import CouldntDecodeError

            mock_audio_seg.from_mp3.side_effect = CouldntDecodeError("Decode error")

            mock_combined = Mock()
            mock_combined.__len__ = Mock(return_value=0)  # Empty after error
            mock_audio_seg.empty.return_value = mock_combined

            result = creator._create_single_m4b(episode_files)

            # Should handle error gracefully
            assert result is None

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_create_single_m4b_ffmpeg_error(self, mock_init):
        """Test _create_single_m4b with FFmpeg error (assemble_m4b raises)."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.temp_m4b_path = Path("/fake/temp.m4b")
        creator.metadata_path = Path("/fake/metadata.txt")
        creator.final_m4b_path = Path("/fake/final.m4b")
        creator.chapter_titles = []
        creator.cover_image_path = None

        episode_files = [Path("/fake/episode_001.mp3")]

        with (
            patch("pathlib.Path.exists", return_value=False),
            patch("audify.audiobook_creator.AudioSegment") as mock_audio_seg,
            patch(
                "audify.audiobook_creator.track", side_effect=lambda x, **kwargs: x
            ),
            patch.object(creator, "_log_episode_metadata", return_value=1000),
            patch(
                "audify.audiobook_creator.assemble_m4b",
                side_effect=subprocess.CalledProcessError(1, "ffmpeg"),
            ),
        ):
            # Mock successful audio creation
            mock_combined = Mock()
            mock_combined.__len__ = Mock(return_value=5000)
            mock_combined.__add__ = Mock(return_value=mock_combined)
            mock_combined.export = Mock()
            mock_audio_seg.empty.return_value = mock_combined
            mock_audio_seg.from_mp3.return_value = Mock(__len__=Mock(return_value=2500))

            # Should raise the subprocess error
            with pytest.raises(subprocess.CalledProcessError):
                creator._create_single_m4b(episode_files)

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_create_single_m4b_ffmpeg_not_found(self, mock_init):
        """Test _create_single_m4b with FFmpeg not found (assemble_m4b raises)."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.temp_m4b_path = Path("/fake/temp.m4b")
        creator.metadata_path = Path("/fake/metadata.txt")
        creator.final_m4b_path = Path("/fake/final.m4b")
        creator.chapter_titles = []
        creator.cover_image_path = None

        episode_files = [Path("/fake/episode_001.mp3")]

        with (
            patch("pathlib.Path.exists", return_value=False),
            patch("audify.audiobook_creator.AudioSegment") as mock_audio_seg,
            patch(
                "audify.audiobook_creator.track", side_effect=lambda x, **kwargs: x
            ),
            patch.object(creator, "_log_episode_metadata", return_value=1000),
            patch(
                "audify.audiobook_creator.assemble_m4b",
                side_effect=FileNotFoundError("ffmpeg not found"),
            ),
        ):
            # Mock successful audio creation
            mock_combined = Mock()
            mock_combined.__len__ = Mock(return_value=5000)
            mock_combined.__add__ = Mock(return_value=mock_combined)
            mock_combined.export = Mock()
            mock_audio_seg.empty.return_value = mock_combined
            mock_audio_seg.from_mp3.return_value = Mock(__len__=Mock(return_value=2500))

            # Mock FFmpeg not found - kept for reference

            # Should raise FileNotFoundError
            with pytest.raises(FileNotFoundError):
                creator._create_single_m4b(episode_files)

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_split_episodes_by_duration(self, mock_init):
        """Test _split_episodes_by_duration delegates to AudioProcessor."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        episode_files = [Path("/fake/episode_001.mp3"), Path("/fake/episode_002.mp3")]

        with patch(
            "audify.audiobook_creator.AudioProcessor.split_audio_by_duration"
        ) as mock_split:
            mock_split.return_value = [
                [Path("/fake/episode_001.mp3")],
                [Path("/fake/episode_002.mp3")],
            ]

            result = creator._split_episodes_by_duration(episode_files, max_hours=5.0)

            mock_split.assert_called_once_with(episode_files, 5.0)
            assert result == [
                [Path("/fake/episode_001.mp3")],
                [Path("/fake/episode_002.mp3")],
            ]

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_create_temp_m4b_for_chunk_exists(self, mock_init):
        """Test _create_temp_m4b_for_chunk when temp file already exists."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.audiobook_path = Path("/fake/audiobook")
        creator.file_name = "test"

        chunk_files = [Path("/fake/episode_001.mp3")]
        chunk_temp_path = Path("/fake/audiobook/test_part1.tmp.m4b")

        with (
            patch.object(Path, "exists", return_value=True),
            patch("audify.audiobook_creator.logger.info") as mock_logger,
        ):
            result = creator._create_temp_m4b_for_chunk(chunk_files, 0)

            assert result == chunk_temp_path
            mock_logger.assert_called()

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_create_temp_m4b_for_chunk_create_new(self, mock_init):
        """Test _create_temp_m4b_for_chunk creates new temp file."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.audiobook_path = Path("/fake/audiobook")
        creator.file_name = "test"

        chunk_files = [Path("/fake/episode_001.mp3")]
        chunk_temp_path = Path("/fake/audiobook/test_part1.tmp.m4b")

        with (
            patch.object(Path, "exists", return_value=False),
            patch(
                "audify.audiobook_creator.AudioProcessor.combine_audio_files"
            ) as mock_combine,
            patch("audify.audiobook_creator.logger.info") as mock_logger,
        ):
            result = creator._create_temp_m4b_for_chunk(chunk_files, 0)

            assert result == chunk_temp_path
            mock_combine.assert_called_once_with(
                chunk_files,
                chunk_temp_path,
                output_format="mp4",
                description="Combining Chunk 1",
            )
            mock_logger.assert_called()

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_create_metadata_for_chunk(self, mock_init):
        """Test _create_metadata_for_chunk creates metadata file."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.audiobook_path = Path("/fake/audiobook")
        creator.chapter_titles = ["Chapter 1", "Chapter 2"]
        creator._chunk_count = None

        chunk_files = [
            Path("/fake/episode_001.mp3"),
            Path("/fake/episode_002.mp3"),
        ]

        with (
            patch(
                "audify.audiobook_creator.write_metadata_header"
            ) as mock_write_header,
            patch(
                "audify.audiobook_creator.AudioProcessor.get_duration"
            ) as mock_get_duration,
            patch("audify.audiobook_creator.append_chapter_metadata") as mock_append,
            patch("audify.audiobook_creator.logger.info") as mock_logger,
            patch("audify.audiobook_creator.logger.warning") as mock_warning,
        ):
            mock_get_duration.side_effect = [100.0, 200.0]  # durations in seconds
            mock_append.side_effect = [
                100000,
                300000,
            ]  # new start times after each chapter

            result = creator._create_metadata_for_chunk(chunk_files, 0)

            # Verify metadata file path
            expected_path = Path("/fake/audiobook/chapters_part1.txt")
            assert result == expected_path

            # Verify header written
            mock_write_header.assert_called_once_with(expected_path, {})

            # Verify durations fetched
            assert mock_get_duration.call_count == 2
            mock_get_duration.assert_any_call(str(chunk_files[0]))
            mock_get_duration.assert_any_call(str(chunk_files[1]))

            # Verify metadata appended
            assert mock_append.call_count == 2
            mock_append.assert_any_call(expected_path, "Chapter 1", 0, 100.0)
            mock_append.assert_any_call(expected_path, "Chapter 2", 100000, 200.0)

            mock_logger.assert_called()
            mock_warning.assert_not_called()


class TestAudiobookEpubCreator:
    """Test the AudiobookEpubCreator specialized class."""

    @patch("audify.readers.ebook.EpubReader")
    @patch("audify.audiobook_creator.BaseSynthesizer.__init__")
    @patch("pathlib.Path.exists", return_value=True)
    @patch("pathlib.Path.mkdir")
    def test_epub_creator_initialization_success(
        self, mock_mkdir, mock_exists, mock_base_init, mock_epub_reader, test_epub_file
    ):
        """Test successful AudiobookEpubCreator initialization."""
        # Setup mocks
        mock_epub_instance = Mock()
        mock_epub_instance.get_language.return_value = "en"
        mock_epub_instance.title = "Test Book"
        mock_epub_instance.get_cover_image.return_value = None
        mock_epub_instance.get_chapters = Mock(return_value=["Ch1", "Ch2"])
        mock_epub_reader.return_value = mock_epub_instance

        from audify.audiobook_creator import AudiobookEpubCreator

        creator = AudiobookEpubCreator(
            path=str(test_epub_file), llm_model="test-model"
        )

        # Verify it's properly initialized
        assert hasattr(creator.reader, "get_chapters")

    @patch("audify.readers.pdf.PdfReader")
    @patch("audify.audiobook_creator.BaseSynthesizer.__init__")
    @patch("pathlib.Path.exists", return_value=True)
    @patch("pathlib.Path.mkdir")
    def test_epub_creator_initialization_failure(
        self, mock_mkdir, mock_exists, mock_base_init, mock_pdf_reader, test_pdf_file
    ):
        """Test AudiobookEpubCreator initialization failure with PDF reader."""
        # Setup PDF reader instead of EPUB
        mock_pdf_instance = Mock()
        mock_pdf_reader.return_value = mock_pdf_instance

        from audify.audiobook_creator import AudiobookEpubCreator

        with pytest.raises(ValueError, match="requires an EPUB reader"):
            AudiobookEpubCreator(path=str(test_pdf_file), llm_model="test-model")


class TestAudiobookPdfCreator:
    """Test the AudiobookPdfCreator specialized class."""

    @patch("audify.readers.pdf.PdfReader")
    @patch("audify.audiobook_creator.BaseSynthesizer.__init__")
    @patch("pathlib.Path.exists", return_value=True)
    @patch("pathlib.Path.mkdir")
    def test_pdf_creator_initialization(
        self, mock_mkdir, mock_exists, mock_base_init, mock_pdf_reader, test_pdf_file
    ):
        """Test AudiobookPdfCreator initialization."""
        # Setup mocks
        mock_pdf_instance = Mock()
        mock_pdf_reader.return_value = mock_pdf_instance

        from audify.audiobook_creator import AudiobookPdfCreator

        creator = AudiobookPdfCreator(path=str(test_pdf_file), llm_model="test-model")

        # Should initialize without error
        assert creator is not None

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_pdf_create_audiobook_series_success(self, mock_init):
        """Test successful PDF audiobook series creation."""
        from audify.audiobook_creator import AudiobookPdfCreator
        from audify.readers.pdf import PdfReader

        creator = AudiobookPdfCreator.__new__(AudiobookPdfCreator)
        creator.confirm = False
        creator.language = "en"
        creator.resolved_language = "en"
        creator.translate = None
        creator.title = "Test PDF Book"

        # Mock PDF reader
        mock_reader = Mock(spec=PdfReader)
        mock_reader.cleaned_text = "This is a long PDF text content " * 50
        creator.reader = mock_reader

        with (
            patch.object(
                creator, "generate_audiobook_script", return_value="Generated script"
            ),
            patch.object(
                creator,
                "synthesize_episode",
                return_value=Path("/fake/episode_001.mp3"),
            ),
            patch("pathlib.Path.exists", return_value=True),
        ):
            result = creator.create_audiobook_series()

            assert len(result) == 1
            assert result[0] == Path("/fake/episode_001.mp3")

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_pdf_create_audiobook_series_with_confirmation(self, mock_init):
        """Test PDF audiobook series creation with user confirmation."""
        from audify.audiobook_creator import AudiobookPdfCreator
        from audify.readers.pdf import PdfReader

        creator = AudiobookPdfCreator.__new__(AudiobookPdfCreator)
        creator.confirm = True
        creator.language = "en"
        creator.resolved_language = "en"
        creator.translate = None
        creator.title = "Test PDF Book"

        # Mock PDF reader
        mock_reader = Mock(spec=PdfReader)
        mock_reader.cleaned_text = "PDF content"
        creator.reader = mock_reader

        with (
            patch("builtins.input", return_value="y"),
            patch.object(
                creator, "generate_audiobook_script", return_value="Generated script"
            ),
            patch.object(
                creator,
                "synthesize_episode",
                return_value=Path("/fake/episode_001.mp3"),
            ),
            patch("pathlib.Path.exists", return_value=True),
        ):
            result = creator.create_audiobook_series()

            assert len(result) == 1

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_pdf_create_audiobook_series_user_cancels(self, mock_init):
        """Test PDF audiobook series creation when user cancels."""
        from audify.audiobook_creator import AudiobookPdfCreator
        from audify.readers.pdf import PdfReader

        creator = AudiobookPdfCreator.__new__(AudiobookPdfCreator)
        creator.confirm = True

        # Mock PDF reader
        mock_reader = Mock(spec=PdfReader)
        mock_reader.cleaned_text = "PDF content"
        creator.reader = mock_reader

        with patch("builtins.input", return_value="n"):
            result = creator.create_audiobook_series()

            assert result == []

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_pdf_create_audiobook_series_empty_text(self, mock_init):
        """Test PDF audiobook series creation with empty text."""
        from audify.audiobook_creator import AudiobookPdfCreator
        from audify.readers.pdf import PdfReader

        creator = AudiobookPdfCreator.__new__(AudiobookPdfCreator)
        creator.confirm = False

        # Mock PDF reader with empty text
        mock_reader = Mock(spec=PdfReader)
        mock_reader.cleaned_text = ""
        creator.reader = mock_reader

        result = creator.create_audiobook_series()

        assert result == []

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_pdf_create_audiobook_series_short_text_warning(self, mock_init):
        """Test PDF audiobook series creation with short text warning."""
        from audify.audiobook_creator import AudiobookPdfCreator
        from audify.readers.pdf import PdfReader

        creator = AudiobookPdfCreator.__new__(AudiobookPdfCreator)
        creator.confirm = False
        creator.language = "en"
        creator.resolved_language = "en"
        creator.translate = None
        creator.title = "Test PDF Book"

        # Mock PDF reader with short text (< 200 words)
        mock_reader = Mock(spec=PdfReader)
        mock_reader.cleaned_text = "Short PDF text content."
        creator.reader = mock_reader

        with (
            patch.object(
                creator, "generate_audiobook_script", return_value="Generated script"
            ),
            patch.object(
                creator,
                "synthesize_episode",
                return_value=Path("/fake/episode_001.mp3"),
            ),
            patch("pathlib.Path.exists", return_value=True),
        ):
            result = creator.create_audiobook_series()

            assert len(result) == 1

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_pdf_create_audiobook_series_with_translation(self, mock_init):
        """Test PDF audiobook series creation with translation."""
        from audify.audiobook_creator import AudiobookPdfCreator
        from audify.readers.pdf import PdfReader

        creator = AudiobookPdfCreator.__new__(AudiobookPdfCreator)
        creator.confirm = False
        creator.language = "es"  # Spanish
        creator.resolved_language = "es"
        creator.translate = None
        creator.title = "Libro de Prueba"

        # Mock PDF reader
        mock_reader = Mock(spec=PdfReader)
        mock_reader.cleaned_text = "PDF content in Spanish"
        creator.reader = mock_reader

        with (
            patch(
                "audify.audiobook_creator.translate_sentence",
                return_value="Translated prompt",
            ),
            patch.object(
                creator, "generate_audiobook_script", return_value="Generated script"
            ),
            patch.object(
                creator,
                "synthesize_episode",
                return_value=Path("/fake/episode_001.mp3"),
            ),
            patch("pathlib.Path.exists", return_value=True),
        ):
            result = creator.create_audiobook_series()

            assert len(result) == 1

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_pdf_auth_error_propagates(self, mock_init):
        """A rejected LLM key stops the run instead of returning no episodes."""
        from audify.audiobook_creator import AudiobookPdfCreator
        from audify.readers.pdf import PdfReader
        from audify.utils.api_config import LLMAuthenticationError

        creator = AudiobookPdfCreator.__new__(AudiobookPdfCreator)
        creator.confirm = False
        creator.mode = "full"
        creator.language = "en"
        creator.title = "Book"
        mock_reader = Mock(spec=PdfReader)
        mock_reader.cleaned_text = "PDF content " * 300
        creator.reader = mock_reader

        with (
            patch.object(creator, "verify_tts_provider_available"),
            patch.object(
                creator,
                "generate_audiobook_script",
                side_effect=LLMAuthenticationError("key rejected"),
            ),
            pytest.raises(LLMAuthenticationError),
        ):
            creator.create_audiobook_series()

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_pdf_create_audiobook_series_wrong_reader_type(self, mock_init):
        """Test PDF creator with wrong reader type."""
        from audify.audiobook_creator import AudiobookPdfCreator

        creator = AudiobookPdfCreator.__new__(AudiobookPdfCreator)
        creator.confirm = False

        # Mock wrong reader type (not PdfReader)
        mock_reader = Mock()  # Not spec=PdfReader
        creator.reader = mock_reader

        with pytest.raises(ValueError, match="requires a PDF reader"):
            creator.create_audiobook_series()

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_pdf_create_audiobook_series_episode_not_created(self, mock_init):
        """Test PDF audiobook series when episode file is not created."""
        from audify.audiobook_creator import AudiobookPdfCreator
        from audify.readers.pdf import PdfReader

        creator = AudiobookPdfCreator.__new__(AudiobookPdfCreator)
        creator.confirm = False
        creator.language = "en"
        creator.resolved_language = "en"

        # Mock PDF reader
        mock_reader = Mock(spec=PdfReader)
        mock_reader.cleaned_text = "PDF content"
        creator.reader = mock_reader

        with (
            patch.object(
                creator, "generate_audiobook_script", return_value="Generated script"
            ),
            patch.object(
                creator,
                "synthesize_episode",
                return_value=Path("/fake/episode_001.mp3"),
            ),
            patch("pathlib.Path.exists", return_value=False),
        ):  # Episode not created
            result = creator.create_audiobook_series()

            assert result == []

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_pdf_create_audiobook_series_with_exception(self, mock_init):
        """Test PDF audiobook series creation with exception handling."""
        from audify.audiobook_creator import AudiobookPdfCreator
        from audify.readers.pdf import PdfReader

        creator = AudiobookPdfCreator.__new__(AudiobookPdfCreator)
        creator.confirm = False
        creator.language = "en"
        creator.resolved_language = "en"

        # Mock PDF reader
        mock_reader = Mock(spec=PdfReader)
        mock_reader.cleaned_text = "PDF content"
        creator.reader = mock_reader

        with patch.object(
            creator,
            "generate_audiobook_script",
            side_effect=Exception("Script generation error"),
        ):
            result = creator.create_audiobook_series()

            assert result == []


class TestAudiobookCreatorSynthesize:
    """Test the main synthesize method."""

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_synthesize_success(self, mock_init):
        """Test successful synthesize method."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.path = Path("/fake/test.epub")
        creator.audiobook_path = Path("/fake/audiobook")

        with patch.object(
            creator,
            "create_audiobook_series",
            return_value=[Path("/fake/ep1.mp3"), Path("/fake/ep2.mp3")],
        ):
            result = creator.synthesize()

            assert result == creator.audiobook_path

    @patch("audify.audiobook_creator.AudiobookCreator.__init__", return_value=None)
    def test_synthesize_no_episodes_created(self, mock_init):
        """Test synthesize method when no episodes are created."""
        creator = AudiobookCreator.__new__(AudiobookCreator)
        creator.path = Path("/fake/test.epub")
        creator.audiobook_path = Path("/fake/audiobook")

        with patch.object(creator, "create_audiobook_series", return_value=[]):
            result = creator.synthesize()

            assert result == creator.audiobook_path


class TestM4bBuilderCoverage:
    """Tests targeting uncovered lines in audify/utils/m4b_builder.py."""

    def test_build_ffmpeg_command_cover_not_found_warning(self):
        """build_ffmpeg_command logs a warning when cover_image path doesn't exist."""
        from audify.utils.m4b_builder import build_ffmpeg_command

        cover = Path("/nonexistent/cover.jpg")
        with patch("pathlib.Path.exists", return_value=False):
            with patch("audify.utils.m4b_builder.logger") as mock_log:
                cmd, tmp = build_ffmpeg_command(
                    Path("in.m4b"),
                    Path("meta.txt"),
                    Path("out.m4b"),
                    cover_image=cover,
                )
        mock_log.warning.assert_called_with(f"Cover image not found: {cover}")
        assert tmp is None

    def test_assemble_m4b_cleans_up_temp_cover(self, tmp_path):
        """assemble_m4b deletes the temp cover file in the finally block."""
        from audify.utils.m4b_builder import assemble_m4b

        in_m4b = tmp_path / "in.m4b"
        in_m4b.write_bytes(b"data")
        meta = tmp_path / "meta.txt"
        meta.write_bytes(b"data")
        out_m4b = tmp_path / "out.m4b"
        cover = tmp_path / "cover.jpg"
        cover.write_bytes(b"jpg")

        mock_tmp = MagicMock()
        mock_tmp.name = str(tmp_path / "tmp_cover.jpg")

        with patch(
            "audify.utils.m4b_builder.build_ffmpeg_command",
            return_value=(["ffmpeg", "-y", str(out_m4b)], mock_tmp),
        ):
            with patch("audify.utils.m4b_builder.run_ffmpeg"):
                with patch("pathlib.Path.unlink"):
                    assemble_m4b(in_m4b, meta, out_m4b, cover)

        mock_tmp.close.assert_called_once()

    def test_assemble_m4b_cover_cleanup_exception(self, tmp_path):
        """assemble_m4b logs a warning if temp cover cleanup fails."""
        from audify.utils.m4b_builder import assemble_m4b

        in_m4b = tmp_path / "in.m4b"
        in_m4b.write_bytes(b"data")
        meta = tmp_path / "meta.txt"
        meta.write_bytes(b"data")
        out_m4b = tmp_path / "out.m4b"

        mock_tmp = MagicMock()
        mock_tmp.close.side_effect = Exception("close failed")

        with patch(
            "audify.utils.m4b_builder.build_ffmpeg_command",
            return_value=(["ffmpeg", "-y", str(out_m4b)], mock_tmp),
        ):
            with patch("audify.utils.m4b_builder.run_ffmpeg"):
                with patch("pathlib.Path.unlink"):
                    with patch("audify.utils.m4b_builder.logger") as mock_log:
                        assemble_m4b(in_m4b, meta, out_m4b)

        mock_log.warning.assert_called()


# --- Translated titles (--translate) ----------------------------------------


def _chinese_epub(path: Path, declared: str = "zh") -> Path:
    book = epub.EpubBook()
    book.set_identifier("chandou")
    book.set_title("缠斗")
    book.set_language(declared)
    book.add_author("翟东升")
    chapters = []
    for n, heading in enumerate(["第一章 变局与重构", "第二章 美国根源"], 1):
        chapter = epub.EpubHtml(title=heading, file_name=f"c{n}.xhtml", lang="zh")
        chapter.content = f"<h1>{heading}</h1><p>{'这是正文。' * 60}</p>"
        book.add_item(chapter)
        chapters.append(chapter)
    book.toc = chapters
    book.spine = chapters
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(path), book)
    return path


def _fake_translate(sentence, model=None, src_lang=None, tgt_lang=None, **_):
    return sentence if src_lang == tgt_lang else f"EN {sentence}"


def _creator(
    tmp_path: Path, translate: Optional[str], declared: str = "zh"
) -> AudiobookEpubCreator:
    with patch(
        "audify.audiobook_creator.translate_text", side_effect=_fake_translate
    ):
        return AudiobookEpubCreator(
            path=str(_chinese_epub(tmp_path / "chandou.epub", declared=declared)),
            language="zh",
            translate=translate,
            llm_model="api:test/model",
            confirm=False,
            output_dir=str(tmp_path / "out"),
            task="direct",
        )


class TestTranslatedTitles:
    def test_the_book_title_is_translated_and_names_the_folder(self, tmp_path):
        creator = _creator(tmp_path, "en")
        meta = creator.book_metadata
        assert meta.title == "EN 缠斗"
        assert meta.language == "en"
        assert meta.description.endswith("Original title: 缠斗")
        assert meta.authors == ["翟东升"]
        assert creator.item_folder_title == "EN 缠斗 [en]"

    def test_published_chapter_titles_are_translated_once(self, tmp_path):
        creator = _creator(tmp_path, "en")
        creator.chapter_titles = ["第一章 变局与重构", "第二章 美国根源"]
        with patch(
            "audify.audiobook_creator.translate_text", side_effect=_fake_translate
        ) as llm:
            assert creator.published_chapter_titles() == [
                "EN 第一章 变局与重构",
                "EN 第二章 美国根源",
            ]
            assert creator.published_chapter_titles()[0] == "EN 第一章 变局与重构"
        assert llm.call_count == 2
        cache = creator.audiobook_path / "translations.en.json"
        assert "第二章 美国根源" in json.loads(cache.read_text(encoding="utf-8"))[
            "texts"
        ]
        # The list resume saves (chapter_titles.json) keeps the source titles.
        assert creator.chapter_titles == ["第一章 变局与重构", "第二章 美国根源"]

    @pytest.mark.parametrize("translate", [None, "zh"])
    def test_nothing_is_translated_without_a_translation(self, tmp_path, translate):
        creator = _creator(tmp_path, translate)
        creator.chapter_titles = ["第一章 变局与重构"]
        assert creator.book_metadata.title == "缠斗"
        assert creator.item_folder_title == "缠斗"
        assert "Original title" not in creator.book_metadata.description
        assert creator.published_chapter_titles() == ["第一章 变局与重构"]
        assert not (creator.audiobook_path / "translations.zh.json").exists()
        assert not list(creator.audiobook_path.glob("translations.*.json"))

    def test_an_override_title_wins(self, tmp_path):
        out = tmp_path / "out"
        _creator(tmp_path, "en")  # makes the work folder
        (work,) = [p for p in out.iterdir() if p.is_dir()]
        (work / "metadata.override.json").write_text(
            json.dumps({"title": "Grappling"}), encoding="utf-8"
        )
        creator = _creator(tmp_path, "en")
        assert creator.book_metadata.title == "Grappling"
        assert creator.item_folder_title == "Grappling [en]"
        assert "Original title" not in creator.book_metadata.description

    def test_a_cache_that_cannot_be_written_does_not_abort_the_run(self, tmp_path):
        """Construction translates the title; a write failure must not kill it."""
        out = tmp_path / "out"
        _creator(tmp_path, "en")  # makes the work folder
        (work,) = [p for p in out.iterdir() if p.is_dir()]
        (work / "translations.en.json").unlink(missing_ok=True)
        (work / "translations.en.json.tmp").mkdir()  # the rename target is taken
        creator = _creator(tmp_path, "en")
        assert creator.book_metadata.title == "EN 缠斗"
        assert creator.item_folder_title == "EN 缠斗 [en]"

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_the_announcement_speaks_the_translated_title_once(self, tmp_path):
        creator = _creator(tmp_path, "en")
        tts = _RecordingTTS()
        creator._tts_config = tts
        with (
            patch(
                "audify.audiobook_creator.translate_text",
                side_effect=_fake_translate,
            ),
            patch(
                "audify.audiobook_creator.translate_sentence",
                side_effect=_fake_translate,
            ),
            patch(
                "audify.text_to_speech.translate_sentence", side_effect=_fake_translate
            ),
        ):
            # Pieces under 20 characters are dropped by the splitter (#83).
            body = "这是一个足够长的测试句子，用来检查章节标题的朗读方式。" * 3
            creator.synthesize_episode(body, 1, title="第一章 变局与重构")
        assert "EN 第一章 变局与重构." in tts.texts
        assert not [t for t in tts.texts if "EN EN" in t]
        # What is spoken is what the chapter marker shows.
        creator.chapter_titles = ["第一章 变局与重构"]
        assert f"{creator.published_chapter_titles()[0]}." in tts.texts

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_a_mislabelled_ebook_still_announces_the_narration_language(
        self, tmp_path
    ):
        """The OPF declares en while -l zh -t en translates: no title translator.

        docs/usage.md invites exactly that input, so the announcement must
        still follow the narration instead of staying in the source language.
        """
        creator = _creator(tmp_path, "en", declared="en")
        assert creator.title_translator is None
        tts = _RecordingTTS()
        creator._tts_config = tts
        with (
            patch(
                "audify.audiobook_creator.translate_text",
                side_effect=_fake_translate,
            ),
            patch(
                "audify.audiobook_creator.translate_sentence",
                side_effect=_fake_translate,
            ),
            patch(
                "audify.text_to_speech.translate_sentence", side_effect=_fake_translate
            ),
        ):
            body = "这是一个足够长的测试句子，用来检查章节标题的朗读方式。" * 3
            creator.synthesize_episode(body, 1, title="第一章 变局与重构")
        assert "EN 第一章 变局与重构." in tts.texts
        assert not [t for t in tts.texts if "EN EN" in t]


def _chapter_entries(metadata_path: Path) -> list[tuple[int, str]]:
    """(start in ms, title) of every chapter entry in an FFmpeg metadata file."""
    blocks = metadata_path.read_text(encoding="utf-8").split("[CHAPTER]")[1:]
    entries = []
    for block in blocks:
        fields = dict(
            line.split("=", 1) for line in block.strip().splitlines() if "=" in line
        )
        entries.append((int(fields["START"]), fields["title"]))
    return entries


def _single_m4b_chapters(
    creator: AudiobookEpubCreator, numbers: list[str], titles: list[str]
) -> list[tuple[int, str]]:
    """Combine one second episodes named *numbers* and read back the markers."""
    creator.chapter_titles = titles
    creator.temp_m4b_path = creator.audiobook_path / "book.tmp.m4b"
    creator.final_m4b_path = creator.audiobook_path / "book.m4b"
    creator._initialize_metadata_file()
    episodes = []
    for number in numbers:
        path = creator.episodes_path / f"episode_{number}.mp3"
        AudioSegment.silent(duration=1000).export(str(path), format="mp3")
        episodes.append(path)
    creator._create_single_m4b(sorted(episodes))
    return _chapter_entries(creator.metadata_path)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
class TestSingleM4bChapterTitles:
    """Chapter titles follow the episode number, not the position in the folder."""

    def test_a_missing_episode_does_not_shift_the_later_titles(self, tmp_path):
        """Episode 2 failed, so only 001 and 003 were written."""
        creator = _creator(tmp_path, None)
        entries = _single_m4b_chapters(
            creator, ["001", "003"], ["One", "Two", "Three"]
        )
        assert [title for _, title in entries] == ["One", "Three"]

    def test_a_complete_run_titles_every_episode(self, tmp_path):
        creator = _creator(tmp_path, None)
        entries = _single_m4b_chapters(
            creator, ["001", "002", "003"], ["One", "Two", "Three"]
        )
        assert [title for _, title in entries] == ["One", "Two", "Three"]

    def test_a_file_without_a_number_keeps_its_entry_and_its_offset(self, tmp_path):
        """A stray episode_.mp3 sorts first; its audio is counted either way."""
        creator = _creator(tmp_path, None)
        entries = _single_m4b_chapters(creator, ["", "001"], ["One", "Two"])
        assert len(entries) == 2
        # The second entry starts after the stray file, not at zero.
        assert entries[1][0] >= 1000


class _RecordingTTS(TTSAPIConfig):
    """A TTS provider that records what it is asked to say."""

    def __init__(self):
        super().__init__(voice="Zoey", language="en")
        self.texts: list[str] = []

    def synthesize(self, text: str, output_path: Path) -> bool:
        import wave

        self.texts.append(text)
        with wave.open(str(output_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 2400)
        return True

    def get_available_voices(self) -> list[str]:
        return ["Zoey"]

    def is_available(self) -> bool:
        return True

    @property
    def provider_name(self) -> str:
        return "recording"
