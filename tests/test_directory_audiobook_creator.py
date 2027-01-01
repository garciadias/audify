#!/usr/bin/env python3
"""Tests for DirectoryAudiobookCreator class."""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from audify.audiobook_creator import DirectoryAudiobookCreator
from audify.library.adopt import read_chapters
from audify.utils.api_config import LLMAuthenticationError
from tests.fixtures.audio import m4b_tags, silent_mp3
from tests.fixtures.capabilities import needs_ffmpeg


@pytest.fixture(autouse=True)
def _no_tts_preflight_network():
    """Keep directory runs off the network: the preflight would call the TTS
    server named by TTS_API_URL, which only some machines can reach. Tests of
    the preflight patch verify_tts_ready themselves."""
    with patch("audify.audiobook_creator.verify_tts_ready"):
        yield


class TestDirectoryAudiobookCreatorInitialization:
    """Test DirectoryAudiobookCreator initialization."""

    def test_init_with_non_directory_raises_error(self):
        """Test initialization with non-directory path raises ValueError."""
        with pytest.raises(ValueError, match="Path is not a directory"):
            DirectoryAudiobookCreator(directory_path="not_a_directory.txt")

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("pathlib.Path.mkdir")
    @patch("pathlib.Path.exists", return_value=True)
    def test_init_with_valid_directory(self, mock_exists, mock_mkdir, mock_base_synth):
        """Test initialization with valid directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(directory_path=tmpdir)

            assert creator.directory_path == Path(tmpdir)
            assert creator.language == "en"
            assert creator.voice == "af_bella"
            assert creator.title == Path(tmpdir).name
            assert creator.chapter_titles == []
            assert creator.episode_paths == []


class TestDirectoryAudiobookCreatorGetSupportedFiles:
    """Test _get_supported_files method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("pathlib.Path.mkdir")
    @patch("pathlib.Path.exists", return_value=True)
    def test_get_supported_files(self, mock_exists, mock_mkdir, mock_base_synth):
        """Test getting supported files from directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            Path(tmpdir, "test1.epub").touch()
            Path(tmpdir, "test2.pdf").touch()
            Path(tmpdir, "test3.txt").touch()
            Path(tmpdir, "test4.md").touch()
            Path(tmpdir, "test5.doc").touch()  # Unsupported
            Path(tmpdir, "test6.jpg").touch()  # Unsupported

            creator = DirectoryAudiobookCreator(directory_path=tmpdir)
            files = creator._get_supported_files()

            assert len(files) == 4
            assert all(f.suffix in [".epub", ".pdf", ".txt", ".md"] for f in files)


class TestDirectoryAudiobookCreatorSynthesizeTitleAudio:
    """Test _synthesize_title_audio method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("audify.audiobook_creator.AudioProcessor.convert_wav_to_mp3")
    def test_synthesize_title_audio(self, mock_convert, mock_base_synth):
        """Test synthesizing title audio."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Use the temp directory as output_dir so paths are created there
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            expected_mp3_path = creator.episodes_path / "title_001.mp3"
            mock_convert.return_value = expected_mp3_path

            creator.tts_synthesizer = Mock()
            creator.tts_synthesizer._synthesize_sentences = Mock()

            result = creator._synthesize_title_audio("Test Title", 1)

            assert result == expected_mp3_path
            creator.tts_synthesizer._synthesize_sentences.assert_called_once()


class TestDirectoryAudiobookCreatorCleanText:
    """Test _clean_text_for_audiobook method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("pathlib.Path.mkdir")
    @patch("pathlib.Path.exists", return_value=True)
    def test_clean_text_removes_references(
        self, mock_exists, mock_mkdir, mock_base_synth
    ):
        """Test that clean_text removes citations and references."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(directory_path=tmpdir)

            text_with_refs = "This is text [1] with references (Smith 2020) and URLs http://example.com"
            cleaned = creator._clean_text_for_audiobook(text_with_refs)

            assert "[1]" not in cleaned
            assert "(Smith 2020)" not in cleaned
            assert "http://example.com" not in cleaned


class TestDirectoryAudiobookCreatorSynthesize:
    """Test synthesize method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("pathlib.Path.mkdir")
    @patch("pathlib.Path.exists", return_value=True)
    def test_synthesize_with_no_files(self, mock_exists, mock_mkdir, mock_base_synth):
        """Test synthesize with no supported files returns early."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(directory_path=tmpdir, confirm=False)

            result = creator.synthesize()

            assert result == creator.audiobook_path
            assert len(creator.episode_paths) == 0

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("pathlib.Path.mkdir")
    @patch("pathlib.Path.exists", return_value=True)
    def test_synthesize_with_confirm_cancelled(
        self, mock_exists, mock_mkdir, mock_base_synth
    ):
        """Test synthesize cancels when user says no."""
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "test.epub").touch()

            creator = DirectoryAudiobookCreator(directory_path=tmpdir, confirm=True)

            with patch("builtins.input", return_value="n"):
                result = creator.synthesize()

            assert result == creator.audiobook_path
            assert len(creator.episode_paths) == 0


class TestDirectoryAudiobookCreatorProcessSingleFile:
    """Test _process_single_file method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_process_single_file_unsupported_extension(self, mock_base_synth):
        """Test processing a file with unsupported extension."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            # Create a file with unsupported extension
            test_file = Path(tmpdir) / "test.docx"
            test_file.touch()

            result = creator._process_single_file(test_file, 1)

            # Should return None for unsupported format
            assert result is None

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("audify.audiobook_creator.AudiobookEpubCreator")
    @patch("audify.text_to_speech.BaseSynthesizer")
    def test_process_single_file_epub(
        self, mock_title_synth, mock_epub_creator, mock_base_synth
    ):
        """Test processing an EPUB file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            # Create a test epub file
            test_file = Path(tmpdir) / "test_book.epub"
            test_file.touch()

            # Mock the EpubCreator
            mock_instance = Mock()
            mock_instance.audiobook_path = Path(tmpdir) / "output"
            mock_instance.episodes_path = Path(tmpdir) / "episodes"
            mock_instance.episodes_path.mkdir(parents=True, exist_ok=True)
            episode_path = Path(tmpdir) / "episodes" / "episode_001.mp3"
            episode_path.touch()
            mock_instance.synthesize.return_value = mock_instance.audiobook_path
            mock_epub_creator.return_value = mock_instance

            with patch("pathlib.Path.glob", return_value=[episode_path]):
                creator._process_single_file(test_file, 1)

            # Verify chapter title was added
            assert "test book" in creator.chapter_titles

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("audify.audiobook_creator.AudiobookEpubCreator")
    def test_each_file_inherits_the_directory_run(
        self, mock_epub_creator, mock_base_synth, tmp_path
    ):
        """One file's run is derived from the directory's, not re-specified."""
        creator = DirectoryAudiobookCreator(
            directory_path=tmp_path,
            output_dir=tmp_path / "work",
            voice="pf_dora",
            task="podcast",
            translate="pt",
            mode="process",
        )
        article = tmp_path / "an_article.epub"
        article.touch()
        mock_epub_creator.return_value.episodes_path = tmp_path / "episodes"
        (tmp_path / "episodes").mkdir(parents=True, exist_ok=True)

        creator._process_single_file(article, 7)

        inner = mock_epub_creator.call_args.kwargs["settings"]
        assert inner.source == article
        assert inner.work_dir == creator.audiobook_path / "temp_007"
        assert inner.narration == creator.settings.narration
        assert inner.scripting == creator.settings.scripting
        assert inner.mode == "process"
        assert inner.checks.confirm is False
        assert inner.scope.max_chapters is None

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("audify.audiobook_creator.AudiobookPdfCreator")
    @patch("audify.text_to_speech.BaseSynthesizer")
    def test_process_single_file_pdf(
        self, mock_title_synth, mock_pdf_creator, mock_base_synth
    ):
        """Test processing a PDF file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            # Create a test pdf file
            test_file = Path(tmpdir) / "test_doc.pdf"
            test_file.touch()

            # Mock the PdfCreator
            mock_instance = Mock()
            mock_instance.audiobook_path = Path(tmpdir) / "output"
            mock_instance.episodes_path = Path(tmpdir) / "episodes"
            mock_instance.episodes_path.mkdir(parents=True, exist_ok=True)
            episode_path = Path(tmpdir) / "episodes" / "episode_001.mp3"
            episode_path.touch()
            mock_instance.synthesize.return_value = mock_instance.audiobook_path
            mock_pdf_creator.return_value = mock_instance

            with patch("pathlib.Path.glob", return_value=[episode_path]):
                creator._process_single_file(test_file, 1)

            # Verify chapter title was added
            assert "test doc" in creator.chapter_titles

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_process_single_file_text(self, mock_base_synth):
        """Test processing a text file routes to _process_text_file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            # Create a test text file
            test_file = Path(tmpdir) / "test_article.txt"
            test_file.write_text("This is test content.")

            # Mock _process_text_file
            episode_path = Path(tmpdir) / "episode_001.mp3"
            with patch.object(
                creator, "_process_text_file", return_value=episode_path
            ) as mock_process:
                result = creator._process_single_file(test_file, 1)

                mock_process.assert_called_once()
                assert result == episode_path

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_process_single_file_exception(self, mock_base_synth):
        """Test that exceptions in _process_single_file are handled."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            # Create a test file
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Test content")

            with patch.object(
                creator, "_process_text_file", side_effect=Exception("Test error")
            ):
                result = creator._process_single_file(test_file, 1)

                assert result is None


class TestDirectoryAudiobookCreatorProcessTextFile:
    """Test _process_text_file method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("audify.audiobook_creator.LLMClient")
    @patch("audify.audiobook_creator.AudioProcessor.convert_wav_to_mp3")
    @patch("audify.audiobook_creator.AudioSegment")
    def test_process_text_file_success(
        self, mock_audio_segment, mock_convert, mock_llm_client, mock_base_synth
    ):
        """Test successful text file processing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )

            # Create a test text file
            test_file = Path(tmpdir) / "test_article.txt"
            test_file.write_text("This is test content for the audiobook.")

            # Mock LLM client
            mock_llm_instance = Mock()
            mock_llm_instance.generate_script.return_value = "Generated script"
            mock_llm_client.return_value = mock_llm_instance

            # Mock audio operations
            content_mp3 = creator.episodes_path / "content_001.mp3"
            content_mp3.touch()
            mock_convert.return_value = content_mp3

            # Mock AudioSegment operations
            mock_combined = Mock()
            mock_combined.__add__ = Mock(return_value=mock_combined)
            mock_combined.__iadd__ = Mock(return_value=mock_combined)
            mock_combined.export = Mock()
            mock_audio_segment.empty.return_value = mock_combined
            mock_audio_segment.from_mp3.return_value = Mock()
            mock_audio_segment.silent.return_value = Mock()

            # Mock synthesizer
            creator.tts_synthesizer = Mock()
            creator.tts_synthesizer._synthesize_sentences = Mock()

            # Mock title audio synthesis
            with patch.object(creator, "_synthesize_title_audio", return_value=None):
                result = creator._process_text_file(test_file, 1, "Test Article")

            # Verify result path
            assert result == creator.episodes_path / "episode_001.mp3"
            mock_llm_instance.generate_script.assert_called_once()

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("audify.audiobook_creator.LLMClient")
    @patch("audify.audiobook_creator.AudioProcessor.convert_wav_to_mp3")
    @patch("audify.audiobook_creator.AudioSegment")
    def test_process_text_file_with_translation(
        self, mock_audio_segment, mock_convert, mock_llm_client, mock_base_synth
    ):
        """Test text file processing with translation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir, translate="es"
            )

            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("English content to translate.")

            mock_llm_instance = Mock()
            mock_llm_instance.generate_script.return_value = "Script"
            mock_llm_client.return_value = mock_llm_instance

            content_mp3 = creator.episodes_path / "content_001.mp3"
            content_mp3.touch()
            mock_convert.return_value = content_mp3

            mock_combined = Mock()
            mock_combined.__add__ = Mock(return_value=mock_combined)
            mock_combined.__iadd__ = Mock(return_value=mock_combined)
            mock_combined.export = Mock()
            mock_audio_segment.empty.return_value = mock_combined
            mock_audio_segment.from_mp3.return_value = Mock()

            creator.tts_synthesizer = Mock()
            creator.tts_synthesizer._synthesize_sentences = Mock()

            with (
                patch.object(creator, "_synthesize_title_audio", return_value=None),
                patch(
                    "audify.audiobook_creator.translate_sentence",
                    return_value="Translated sentence",
                ),
            ):
                result = creator._process_text_file(test_file, 1, "Test")

            assert result is not None

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_process_text_file_exception(self, mock_base_synth):
        """Test text file processing handles exceptions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )

            # File that doesn't exist
            test_file = Path(tmpdir) / "nonexistent.txt"

            result = creator._process_text_file(test_file, 1, "Test")

            assert result is None


class TestDirectoryAudiobookCreatorPreflight:
    """Text files reach the LLM directly, so the TTS check runs up front."""

    def _creator(self, tmpdir, mode):
        (Path(tmpdir) / "article.txt").write_text("Some article text")
        creator = DirectoryAudiobookCreator(
            directory_path=tmpdir, output_dir=tmpdir, mode=mode, confirm=False
        )
        return creator

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_failed_preflight_stops_before_any_file(self, mock_base_synth, monkeypatch):
        monkeypatch.delenv("AUDIFY_SKIP_TTS_PREFLIGHT", raising=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = self._creator(tmpdir, "full")
            with (
                patch(
                    "audify.audiobook_creator.verify_tts_ready",
                    side_effect=RuntimeError("cannot synthesize"),
                ),
                patch.object(creator, "_process_single_file") as process,
                pytest.raises(RuntimeError, match="cannot synthesize"),
            ):
                creator.synthesize()
            process.assert_not_called()

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_process_only_skips_preflight(self, mock_base_synth):
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = self._creator(tmpdir, "process")
            with (
                patch("audify.audiobook_creator.verify_tts_ready") as verify,
                patch.object(creator, "_process_single_file", return_value=None),
            ):
                creator.synthesize()
            verify.assert_not_called()

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_skip_flag_skips_preflight(self, mock_base_synth, monkeypatch):
        monkeypatch.setenv("AUDIFY_SKIP_TTS_PREFLIGHT", "1")
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = self._creator(tmpdir, "full")
            with (
                patch("audify.audiobook_creator.verify_tts_ready") as verify,
                patch.object(creator, "_process_single_file", return_value=None),
            ):
                creator.synthesize()
            verify.assert_not_called()


class TestDirectoryAudiobookCreatorAuthFailure:
    """A rejected LLM key stops the run instead of skipping each file."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_text_file_auth_error_propagates(self, mock_base_synth):
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            test_file = Path(tmpdir) / "article.txt"
            test_file.write_text("Some article text")
            with (
                patch.object(
                    creator,
                    "_generate_text_script",
                    side_effect=LLMAuthenticationError("key rejected"),
                ),
                pytest.raises(LLMAuthenticationError),
            ):
                creator._process_text_file(test_file, 1, "Article")

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_single_file_auth_error_propagates(self, mock_base_synth):
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            test_file = Path(tmpdir) / "article.txt"
            test_file.write_text("Some article text")
            with (
                patch.object(
                    creator,
                    "_process_text_file",
                    side_effect=LLMAuthenticationError("key rejected"),
                ),
                pytest.raises(LLMAuthenticationError),
            ):
                creator._process_single_file(test_file, 1)


class TestDirectoryAudiobookCreatorSynthesizeFull:
    """Test full synthesize method scenarios."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_synthesize_with_files_success(self, mock_base_synth):
        """Test synthesize with files that process successfully."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir, confirm=False
            )

            # Create a test file
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Test content")

            # Create mock episode output
            episode_path = creator.episodes_path / "episode_001.mp3"

            with (
                patch.object(
                    creator, "_process_single_file", return_value=episode_path
                ),
                patch.object(creator, "create_m4b") as mock_create_m4b,
                patch("pathlib.Path.exists", return_value=True),
            ):
                result = creator.synthesize()

                assert result == creator.audiobook_path
                assert len(creator.episode_paths) == 1
                mock_create_m4b.assert_called_once()

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_synthesize_with_failed_files(self, mock_base_synth):
        """Test synthesize when file processing fails."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir, confirm=False
            )

            # Create a test file
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Test content")

            with (
                patch.object(creator, "_process_single_file", return_value=None),
                patch.object(creator, "create_m4b") as mock_create_m4b,
            ):
                result = creator.synthesize()

                assert result == creator.audiobook_path
                assert len(creator.episode_paths) == 0
                # create_m4b should not be called if no episodes
                mock_create_m4b.assert_not_called()

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_synthesize_with_user_confirmation_yes(self, mock_base_synth):
        """Test synthesize with user confirmation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir, confirm=True
            )

            # Create a test file
            test_file = Path(tmpdir) / "test.epub"
            test_file.touch()

            episode_path = creator.episodes_path / "episode_001.mp3"

            with (
                patch("builtins.input", return_value="y"),
                patch.object(
                    creator, "_process_single_file", return_value=episode_path
                ),
                patch.object(creator, "create_m4b"),
                patch("pathlib.Path.exists", return_value=True),
            ):
                creator.synthesize()

                assert len(creator.episode_paths) == 1


class TestDirectoryAudiobookCreatorSynthesizeTitleAudioExtended:
    """Extended tests for _synthesize_title_audio method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("audify.audiobook_creator.AudioProcessor.convert_wav_to_mp3")
    def test_synthesize_title_audio_already_exists(self, mock_convert, mock_base_synth):
        """Test synthesizing title audio when it already exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )

            # Create existing title audio file
            title_mp3_path = creator.episodes_path / "title_001.mp3"
            title_mp3_path.touch()

            creator.tts_synthesizer = Mock()

            result = creator._synthesize_title_audio("Test Title", 1)

            assert result == title_mp3_path
            # Synthesizer should not be called
            creator.tts_synthesizer._synthesize_sentences.assert_not_called()

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_synthesize_title_audio_error(self, mock_base_synth):
        """Test synthesizing title audio handles errors."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )

            creator.tts_synthesizer = Mock()
            creator.tts_synthesizer._synthesize_sentences.side_effect = Exception(
                "TTS Error"
            )

            result = creator._synthesize_title_audio("Test Title", 1)

            assert result is None


class TestDirectoryAudiobookCreatorCreateM4b:
    """What a directory run leaves on disk once every file is narrated."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_no_episodes_means_no_m4b(self, mock_base_synth, tmp_path):
        creator = DirectoryAudiobookCreator(
            directory_path=tmp_path, output_dir=tmp_path / "out"
        )

        assert creator.create_m4b() is None
        assert not list(creator.audiobook_path.glob("*.m4b"))

    @needs_ffmpeg
    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_one_m4b_whose_chapters_are_the_files(self, mock_base_synth, tmp_path):
        creator = DirectoryAudiobookCreator(
            directory_path=tmp_path, output_dir=tmp_path / "out"
        )
        creator.chapter_titles = ["First file", "Second file"]
        silent_mp3(creator.episodes_path / "episode_001.mp3", 2)
        silent_mp3(creator.episodes_path / "episode_002.mp3", 2)

        creator.create_m4b()

        m4b = creator.audiobook_path / f"{creator.file_name}.m4b"
        assert creator.m4b_outputs == [m4b]
        assert [mark.title for mark in read_chapters(m4b)] == [
            "First file",
            "Second file",
        ]
        # A directory of files carries no book metadata to tag the M4B with.
        assert "title" not in m4b_tags(m4b)

    @needs_ffmpeg
    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_a_long_directory_becomes_ordered_parts(
        self, mock_base_synth, tmp_path, monkeypatch
    ):
        monkeypatch.setattr("audify.audiobook_creator.MAX_PART_HOURS", 5 / 3600)
        creator = DirectoryAudiobookCreator(
            directory_path=tmp_path, output_dir=tmp_path / "out"
        )
        creator.chapter_titles = ["One", "Two", "Three"]
        for number in (1, 2, 3):
            silent_mp3(creator.episodes_path / f"episode_{number:03d}.mp3", 2)

        creator.create_m4b()

        parts = sorted(creator.audiobook_path.glob("*_part*.m4b"))
        assert len(parts) == 2
        assert creator.m4b_outputs == parts
        assert [mark.title for mark in read_chapters(parts[1])] == ["Three"]
        # No book metadata to tag with, but a player still gets the order.
        assert [m4b_tags(part)["track"] for part in parts] == ["1/2", "2/2"]
