#!/usr/bin/env python3
"""Tests for DirectoryAudiobookCreator class."""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from audify.audiobook_creator import DirectoryAudiobookCreator
from audify.utils.api_config import LLMAuthenticationError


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


class TestDirectoryAudiobookCreatorInitializeMetadata:
    """Test _initialize_metadata_file method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_initialize_metadata_file(self, mock_base_synth):
        """Test metadata file initialization."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Use the temp directory as output_dir so paths are created there
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator._initialize_metadata_file()

            assert creator.metadata_path.exists()
            content = creator.metadata_path.read_text()
            assert ";FFMETADATA1" in content
            assert "major_brand=M4A" in content


class TestDirectoryAudiobookCreatorLogEpisodeMetadata:
    """Test _log_episode_metadata method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_log_episode_metadata(self, mock_base_synth):
        """Test logging episode metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Use the temp directory as output_dir so paths are created there
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator._initialize_metadata_file()

            end_time = creator._log_episode_metadata(
                episode_number=1,
                start_time_ms=0,
                duration_s=60.5,
                chapter_title="Test Chapter",
            )

            assert end_time == 60500
            content = creator.metadata_path.read_text()
            assert "[CHAPTER]" in content
            assert "title=Test Chapter" in content
            assert "START=0" in content
            assert "END=60500" in content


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
    def test_process_single_file_epub(self, mock_epub_creator, mock_base_synth):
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
    def test_process_single_file_pdf(self, mock_pdf_creator, mock_base_synth):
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


class TestDirectoryAudiobookCreatorCreateM4b:
    """Test create_m4b method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_create_m4b_no_episodes(self, mock_base_synth):
        """Test create_m4b with no episode files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )

            # No episode files in the directory
            result = creator.create_m4b()

            # Should return early with no episodes
            assert result is None

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("subprocess.run")
    @patch("audify.audiobook_creator.AudioSegment")
    @patch("audify.audiobook_creator.track")
    def test_create_m4b_success(
        self, mock_tqdm, mock_audio_segment, mock_subprocess, mock_base_synth
    ):
        """Test successful M4B creation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator.chapter_titles = ["Chapter 1", "Chapter 2"]

            # Create mock episode files
            ep1 = creator.episodes_path / "episode_001.mp3"
            ep2 = creator.episodes_path / "episode_002.mp3"
            ep1.touch()
            ep2.touch()

            # Mock tqdm to just pass through
            mock_tqdm.side_effect = lambda x, **kwargs: x

            # Mock audio segments
            mock_combined = Mock()
            mock_combined.__len__ = Mock(return_value=5000)
            mock_combined.__add__ = Mock(return_value=mock_combined)
            mock_combined.__iadd__ = Mock(return_value=mock_combined)
            mock_combined.export = Mock()
            mock_audio_segment.empty.return_value = mock_combined

            mock_audio = Mock()
            mock_audio.__len__ = Mock(return_value=2500)
            mock_audio_segment.from_mp3.return_value = mock_audio

            # Mock subprocess
            mock_result = Mock()
            mock_result.stdout = ""
            mock_result.stderr = ""
            mock_subprocess.return_value = mock_result

            creator.create_m4b()

            # Verify FFmpeg was called
            mock_subprocess.assert_called_once()

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("pathlib.Path.glob")
    def test_create_m4b_with_splitting(self, mock_glob, mock_base_synth):
        """Test create_m4b with duration >14 hours triggers splitting."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator.chapter_titles = [
                "Chapter 1",
                "Chapter 2",
                "Chapter 3",
                "Chapter 4",
            ]

            # Mock episode files (4 episodes)
            episode_files = [
                creator.episodes_path / "episode_001.mp3",
                creator.episodes_path / "episode_002.mp3",
                creator.episodes_path / "episode_003.mp3",
                creator.episodes_path / "episode_004.mp3",
            ]
            mock_glob.return_value = episode_files

            # Mock chunks: split into 2 chunks of 2 episodes each
            chunk1 = episode_files[:2]
            chunk2 = episode_files[2:]

            with (
                patch.object(
                    creator, "_calculate_total_duration"
                ) as mock_calc_duration,
                patch.object(
                    creator,
                    "_split_episodes_by_duration",
                    return_value=[chunk1, chunk2],
                ),
                patch.object(creator, "_create_temp_m4b_for_chunk") as mock_create_temp,
                patch.object(creator, "_create_metadata_for_chunk") as mock_create_meta,
                patch("audify.audiobook_creator.assemble_m4b") as mock_assemble,
                patch(
                    "pathlib.Path.exists", return_value=True
                ),  # Make temp paths exist
            ):
                # Mock calculate_total_duration to return 16 hours for total
                # (above the 14h threshold), 8 hours per chunk.
                mock_calc_duration.side_effect = [
                    16 * 3600,  # total duration
                    8 * 3600,  # chunk1 duration
                    8 * 3600,  # chunk2 duration
                ]

                # Mock temporary M4B paths
                temp_path1 = creator.audiobook_path / "test_part1.tmp.m4b"
                temp_path2 = creator.audiobook_path / "test_part2.tmp.m4b"
                mock_create_temp.side_effect = [temp_path1, temp_path2]

                # Mock metadata paths
                meta_path1 = creator.audiobook_path / "chapters_part1.txt"
                meta_path2 = creator.audiobook_path / "chapters_part2.txt"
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
                expected_final_path1 = (
                    creator.audiobook_path / f"{creator.file_name}_part1.m4b"
                )
                expected_final_path2 = (
                    creator.audiobook_path / f"{creator.file_name}_part2.m4b"
                )
                mock_assemble.assert_any_call(
                    temp_path1,
                    meta_path1,
                    expected_final_path1,
                    None,
                )
                mock_assemble.assert_any_call(
                    temp_path2,
                    meta_path2,
                    expected_final_path2,
                    None,
                )

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("subprocess.run")
    @patch("audify.audiobook_creator.AudioSegment")
    @patch("audify.audiobook_creator.track")
    def test_create_m4b_ffmpeg_error(
        self, mock_tqdm, mock_audio_segment, mock_subprocess, mock_base_synth
    ):
        """Test M4B creation with FFmpeg error."""
        import subprocess as sp

        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator.chapter_titles = ["Chapter 1"]

            ep1 = creator.episodes_path / "episode_001.mp3"
            ep1.touch()

            mock_tqdm.side_effect = lambda x, **kwargs: x

            mock_combined = Mock()
            mock_combined.__len__ = Mock(return_value=5000)
            mock_combined.__add__ = Mock(return_value=mock_combined)
            mock_combined.__iadd__ = Mock(return_value=mock_combined)
            mock_combined.export = Mock()
            mock_audio_segment.empty.return_value = mock_combined
            mock_ep_audio = Mock(__len__=Mock(return_value=2500))
            mock_audio_segment.from_mp3.return_value = mock_ep_audio

            # Mock FFmpeg failure
            error = sp.CalledProcessError(1, "ffmpeg")
            error.stdout = ""
            error.stderr = "FFmpeg error"
            mock_subprocess.side_effect = error

            with pytest.raises(sp.CalledProcessError):
                creator.create_m4b()

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_split_episodes_by_duration(self, mock_base_synth):
        """Test _split_episodes_by_duration delegates to AudioProcessor."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            episode_files = [
                creator.episodes_path / "episode_001.mp3",
                creator.episodes_path / "episode_002.mp3",
            ]

            with patch(
                "audify.audiobook_creator.AudioProcessor.split_audio_by_duration"
            ) as mock_split:
                mock_split.return_value = [[episode_files[0]], [episode_files[1]]]

                result = creator._split_episodes_by_duration(
                    episode_files, max_hours=5.0
                )

                mock_split.assert_called_once_with(episode_files, 5.0)
                assert result == [[episode_files[0]], [episode_files[1]]]

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_create_temp_m4b_for_chunk_exists(self, mock_base_synth):
        """Test _create_temp_m4b_for_chunk when temp file already exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator.file_name = "test"

            chunk_files = [creator.episodes_path / "episode_001.mp3"]
            chunk_temp_path = creator.audiobook_path / "test_part1.tmp.m4b"

            with (
                patch.object(Path, "exists", return_value=True),
                patch("audify.audiobook_creator.logger.info") as mock_logger,
            ):
                result = creator._create_temp_m4b_for_chunk(chunk_files, 0)

                assert result == chunk_temp_path
                mock_logger.assert_called()

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_create_temp_m4b_for_chunk_create_new(self, mock_base_synth):
        """Test _create_temp_m4b_for_chunk creates new temp file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator.file_name = "test"

            chunk_files = [creator.episodes_path / "episode_001.mp3"]
            chunk_temp_path = creator.audiobook_path / "test_part1.tmp.m4b"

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

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_create_metadata_for_chunk(self, mock_base_synth):
        """Test _create_metadata_for_chunk creates metadata file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator.chapter_titles = ["Chapter 1", "Chapter 2"]

            chunk_files = [
                creator.episodes_path / "episode_001.mp3",
                creator.episodes_path / "episode_002.mp3",
            ]

            with (
                patch(
                    "audify.audiobook_creator.write_metadata_header"
                ) as mock_write_header,
                patch(
                    "audify.audiobook_creator.AudioProcessor.get_duration"
                ) as mock_get_duration,
                patch(
                    "audify.audiobook_creator.append_chapter_metadata"
                ) as mock_append,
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
                expected_path = creator.audiobook_path / "chapters_part1.txt"
                assert result == expected_path

                # Verify header written
                mock_write_header.assert_called_once_with(expected_path)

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

    @patch("audify.audiobook_creator.BaseSynthesizer")
    def test_create_metadata_for_chunk_second_chunk_starts_at_zero(
        self, mock_base_synth
    ):
        """Each chunk's metadata file must be self-contained: timestamps must
        restart at 0 so the resulting per-part M4B has an accurate table of
        contents instead of one continuing the full-book timeline.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator.chapter_titles = [
                "Chapter 1",
                "Chapter 2",
                "Chapter 3",
                "Chapter 4",
            ]

            # Chunk 2 covers episodes 3 and 4 (indices 2, 3 in chapter_titles).
            chunk_files = [
                creator.episodes_path / "episode_003.mp3",
                creator.episodes_path / "episode_004.mp3",
            ]

            with (
                patch(
                    "audify.audiobook_creator.write_metadata_header"
                ) as mock_write_header,
                patch(
                    "audify.audiobook_creator.AudioProcessor.get_duration"
                ) as mock_get_duration,
                patch(
                    "audify.audiobook_creator.append_chapter_metadata"
                ) as mock_append,
            ):
                mock_get_duration.side_effect = [50.0, 75.0]
                mock_append.side_effect = [50000, 125000]

                result = creator._create_metadata_for_chunk(chunk_files, 1)

                # Metadata file is part-2 specific.
                expected_path = creator.audiobook_path / "chapters_part2.txt"
                assert result == expected_path
                mock_write_header.assert_called_once_with(expected_path)

                # Each per-part TOC must restart from 0, NOT pick up where the
                # previous part left off. This is the bug we're guarding
                # against: chunks must not share a global timeline.
                first_call_args = mock_append.call_args_list[0].args
                assert first_call_args[0] == expected_path
                assert first_call_args[1] == "Chapter 3"
                assert first_call_args[2] == 0  # start_ms must be 0

                # Titles come from chapter_titles by episode index, so chunk 2
                # uses entries for episodes 3 and 4.
                mock_append.assert_any_call(expected_path, "Chapter 3", 0, 50.0)
                mock_append.assert_any_call(expected_path, "Chapter 4", 50000, 75.0)


class TestDirectoryAudiobookCreatorCreateSingleM4b:
    """Test _create_single_m4b method."""

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("audify.audiobook_creator.AudioSegment")
    @patch("audify.audiobook_creator.track")
    def test_create_single_m4b_empty_audio(
        self, mock_tqdm, mock_audio_segment, mock_base_synth
    ):
        """Test _create_single_m4b with empty combined audio."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator.temp_m4b_path = creator.audiobook_path / "temp.m4b"
            creator.chapter_titles = []

            mock_tqdm.side_effect = lambda x, **kwargs: x

            # Mock empty audio
            mock_combined = Mock()
            mock_combined.__len__ = Mock(return_value=0)
            mock_combined.__add__ = Mock(return_value=mock_combined)
            mock_combined.__iadd__ = Mock(return_value=mock_combined)
            mock_audio_segment.empty.return_value = mock_combined

            from pydub.exceptions import CouldntDecodeError

            mock_audio_segment.from_mp3.side_effect = CouldntDecodeError("Error")

            episode_files = [Path(tmpdir) / "episode_001.mp3"]

            result = creator._create_single_m4b(episode_files)

            # Should return early with empty audio
            assert result is None

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("subprocess.run")
    @patch("audify.audiobook_creator.AudioSegment")
    @patch("audify.audiobook_creator.track")
    def test_create_single_m4b_existing_temp_file(
        self, mock_tqdm, mock_audio_segment, mock_subprocess, mock_base_synth
    ):
        """Test _create_single_m4b when temp file already exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )

            # Create temp M4B file that already exists
            creator.temp_m4b_path = creator.audiobook_path / "temp.m4b"
            creator.temp_m4b_path.touch()
            creator.final_m4b_path = creator.audiobook_path / "final.m4b"
            creator._initialize_metadata_file()
            creator.chapter_titles = []

            mock_tqdm.side_effect = lambda x, **kwargs: x

            mock_result = Mock()
            mock_result.stdout = ""
            mock_result.stderr = ""
            mock_subprocess.return_value = mock_result

            episode_files = [Path(tmpdir) / "episode_001.mp3"]

            creator._create_single_m4b(episode_files)

            # Should skip audio combination and go straight to FFmpeg
            mock_audio_segment.from_mp3.assert_not_called()
            mock_subprocess.assert_called_once()

    @patch("audify.audiobook_creator.BaseSynthesizer")
    @patch("subprocess.run")
    @patch("audify.audiobook_creator.AudioSegment")
    @patch("audify.audiobook_creator.track")
    def test_create_single_m4b_ffmpeg_not_found(
        self, mock_tqdm, mock_audio_segment, mock_subprocess, mock_base_synth
    ):
        """Test _create_single_m4b when FFmpeg is not found."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creator = DirectoryAudiobookCreator(
                directory_path=tmpdir, output_dir=tmpdir
            )
            creator.temp_m4b_path = creator.audiobook_path / "temp.m4b"
            creator.final_m4b_path = creator.audiobook_path / "final.m4b"
            creator._initialize_metadata_file()
            creator.chapter_titles = ["Chapter 1"]

            mock_tqdm.side_effect = lambda x, **kwargs: x

            mock_combined = Mock()
            mock_combined.__len__ = Mock(return_value=5000)
            mock_combined.__add__ = Mock(return_value=mock_combined)
            mock_combined.__iadd__ = Mock(return_value=mock_combined)
            mock_combined.export = Mock()
            mock_audio_segment.empty.return_value = mock_combined
            mock_ep_audio = Mock(__len__=Mock(return_value=2500))
            mock_audio_segment.from_mp3.return_value = mock_ep_audio

            # Mock FFmpeg not found
            mock_subprocess.side_effect = FileNotFoundError("ffmpeg not found")

            episode_files = [Path(tmpdir) / "episode_001.mp3"]

            with pytest.raises(FileNotFoundError):
                creator._create_single_m4b(episode_files)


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
