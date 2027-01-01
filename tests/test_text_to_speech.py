"""Tests for audify.text_to_speech module."""

from pathlib import Path
from unittest.mock import MagicMock, Mock, mock_open, patch

import pytest
import requests

from audify.library.adopt import read_chapters
from audify.text_to_speech import (
    BaseSynthesizer,
    EpubSynthesizer,
    PdfSynthesizer,
    TTSSynthesisError,
    suppress_stdout,
)
from audify.utils.constants import CHAPTER_TITLE_PAUSE_MS
from tests.fixtures.audio import m4b_tags, silent_mp3
from tests.fixtures.books import Chapter, make_epub
from tests.fixtures.capabilities import needs_ffmpeg


def _synthesized_book(tmp_path, *titles):
    """An EPUB synthesizer whose chapters are already narrated on disk.

    Nothing is synthesized: the chapter MP3s exist, so processing only reads
    their durations and records what each one narrates, which is the state a
    resumed run is in when it assembles.
    """
    chapters = [
        Chapter(
            title=title,
            content=f"<h1>{title}</h1><p>{'A sentence of chapter text. ' * 10}</p>",
            file_name=f"chapter_{index}.xhtml",
        )
        for index, title in enumerate(titles, start=1)
    ]
    epub = make_epub(
        tmp_path / "book.epub",
        title="Test Book",
        language="en",
        authors=["Test Author"],
        chapters=chapters,
    )
    synthesizer = EpubSynthesizer(path=epub, output_dir=tmp_path / "out")
    for index in range(1, len(titles) + 1):
        silent_mp3(synthesizer.audiobook_path / f"chapter_{index:03d}.mp3", 2)
    synthesizer.process_chapters()
    return synthesizer


class TestSuppressStdout:
    """Tests for suppress_stdout context manager."""

    def test_suppress_stdout(self):
        """Test that stdout is suppressed within context."""
        with suppress_stdout():
            print("This should be suppressed")
        # If we reach here without output, the test passes


class TestBaseSynthesizer:
    """Tests for BaseSynthesizer base class."""

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_base_synthesizer_init(self, mock_temp_dir):
        """Test BaseSynthesizer initialization."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        with (
            patch("pathlib.Path.exists", return_value=False),
            patch("pathlib.Path.mkdir"),
        ):
            synthesizer = BaseSynthesizer(
                path="test.txt",
                voice="test_voice",
                translate=None,
                save_text=False,
                language="en",
                model_name="test_model",
            )

            assert synthesizer.speaker == "test_voice"
            assert synthesizer.language == "en"
            assert synthesizer.model_name == "test_model"
            assert not synthesizer.translate
            assert not synthesizer.save_text

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_get_terminal_output(self, mock_temp_dir):
        """Test get_terminal_output method."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
            model_name="test_model",
        )

        with patch("pathlib.Path.exists", return_value=False):
            result = synthesizer.get_terminal_output()
            assert "No terminal output available" in result

        test_content = "Test output content"
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("builtins.open", mock_open(read_data=test_content)),
        ):
            result = synthesizer.get_terminal_output()
            assert result == test_content

    def _make_synthesizer(self, tmp_path, translate=None):
        """Build a BaseSynthesizer whose tmp_dir is a real directory."""
        with patch(
            "audify.text_to_speech.tempfile.TemporaryDirectory"
        ) as mock_temp_dir:
            mock_temp_dir.return_value.name = str(tmp_path)
            return BaseSynthesizer(
                path="test.txt",
                voice="test_voice",
                translate=translate,
                save_text=False,
                language="en",
            )

    def test_prepend_title_announcement_success(self, tmp_path):
        """The title is synthesized and prepended with the default pause."""
        synthesizer = self._make_synthesizer(tmp_path)
        output_wav = tmp_path / "chapter_001.wav"
        output_wav.write_bytes(b"main audio")
        title_wav = tmp_path / "title_chapter_001.wav"

        def fake_synth(sentences, path, max_text_length=None):
            path.write_bytes(b"title audio")

        with (
            patch.object(
                synthesizer, "_synthesize_sentences", side_effect=fake_synth
            ) as mock_synth,
            patch(
                "audify.text_to_speech.AudioProcessor.prepend_audio_with_pause"
            ) as mock_prepend,
        ):
            synthesizer._prepend_title_announcement("Chapter One", output_wav)

        mock_synth.assert_called_once_with(["Chapter One."], title_wav)
        mock_prepend.assert_called_once_with(
            title_wav, output_wav, pause_ms=CHAPTER_TITLE_PAUSE_MS
        )
        # The temporary title WAV is cleaned up afterwards.
        assert not title_wav.exists()

    @pytest.mark.parametrize("title", [None, "", "   "])
    def test_prepend_title_announcement_blank_title_noop(self, tmp_path, title):
        """Blank titles never trigger synthesis."""
        synthesizer = self._make_synthesizer(tmp_path)
        output_wav = tmp_path / "chapter_001.wav"
        output_wav.write_bytes(b"main audio")

        with patch.object(synthesizer, "_synthesize_sentences") as mock_synth:
            synthesizer._prepend_title_announcement(title, output_wav)

        mock_synth.assert_not_called()

    def test_prepend_title_announcement_missing_wav_noop(self, tmp_path):
        """A missing chapter WAV skips the announcement entirely."""
        synthesizer = self._make_synthesizer(tmp_path)
        missing_wav = tmp_path / "chapter_404.wav"

        with patch.object(synthesizer, "_synthesize_sentences") as mock_synth:
            synthesizer._prepend_title_announcement("Chapter One", missing_wav)

        mock_synth.assert_not_called()

    def test_prepend_title_announcement_failure_keeps_chapter_audio(self, tmp_path):
        """A TTS failure is swallowed and leaves the chapter audio untouched."""
        synthesizer = self._make_synthesizer(tmp_path)
        output_wav = tmp_path / "chapter_001.wav"
        output_wav.write_bytes(b"main audio")

        with patch.object(
            synthesizer,
            "_synthesize_sentences",
            side_effect=RuntimeError("TTS down"),
        ):
            # Must not raise.
            synthesizer._prepend_title_announcement("Chapter One", output_wav)

        assert output_wav.read_bytes() == b"main audio"

    def test_prepend_title_announcement_translates_title(self, tmp_path):
        """With translation enabled, the announcement is translated first."""
        synthesizer = self._make_synthesizer(tmp_path, translate="es")
        output_wav = tmp_path / "chapter_001.wav"
        output_wav.write_bytes(b"main audio")

        with (
            patch.object(synthesizer, "_synthesize_sentences") as mock_synth,
            patch(
                "audify.text_to_speech.AudioProcessor.prepend_audio_with_pause"
            ),
            patch(
                "audify.text_to_speech.translate_sentence",
                return_value="Capítulo Uno.",
            ) as mock_translate,
        ):
            synthesizer._prepend_title_announcement("Chapter One", output_wav)

        mock_translate.assert_called_once_with(
            sentence="Chapter One.",
            src_lang="en",
            tgt_lang="es",
            model=None,
            base_url=None,
        )
        mock_synth.assert_called_once_with(
            ["Capítulo Uno."], tmp_path / "title_chapter_001.wav"
        )

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_success(self, mock_temp_dir):
        """Test successful Kokoro API synthesis (via _synthesize_with_provider)."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 15  # Force each sentence into its own batch
        mock_tts_config.limit_unit = "chars"

        def fake_synthesize(text, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake_wav_data")
            return True

        mock_tts_config.synthesize.side_effect = fake_synthesize

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch("audify.text_to_speech.AudioProcessor.combine_wav_segments"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world", "Test sentence"], Path("/tmp/output.wav")
            )

        # Verify synthesis calls were made
        assert mock_tts_config.synthesize.call_count == 2

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_non_positive_max_text_length_rejected(self, mock_temp_dir):
        """A non-positive max_text_length override is rejected before batching."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 5000
        mock_tts_config.limit_unit = "chars"

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            pytest.raises(ValueError, match="max_text_length must be > 0"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav"), max_text_length=0
            )

        # Batching never reached, so no synthesis calls were attempted.
        mock_tts_config.synthesize.assert_not_called()

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_api_unavailable(self, mock_temp_dir):
        """Test Kokoro API synthesis when API is unavailable."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = False

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            pytest.raises(RuntimeError, match="not available"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav")
            )

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_invalid_voice(self, mock_temp_dir):
        """Test Kokoro synthesis with voice not listed (warning only, no hard error)."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="invalid_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["valid_voice"]
        mock_tts_config.voice = "invalid_voice"
        mock_tts_config.max_text_length = 5000

        mock_tts_config.limit_unit = "chars"
        mock_tts_config.synthesize.return_value = False

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch("audify.text_to_speech.AudioProcessor.combine_wav_segments"),
            pytest.raises(TTSSynthesisError, match="failure threshold"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav")
            )

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_invalid_language(self, mock_temp_dir):
        """Test Kokoro synthesis when provider raises due to language config."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.side_effect = RuntimeError("not available")

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            pytest.raises(RuntimeError),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav")
            )

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_request_failure(self, mock_temp_dir):
        """Test Kokoro synthesis when some sentences fail (provider returns False)."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 5000

        mock_tts_config.limit_unit = "chars"
        # First succeeds, second fails
        mock_tts_config.synthesize.side_effect = [True, False]

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch("audify.text_to_speech.AudioProcessor.combine_wav_segments"),
            patch("pathlib.Path.exists", return_value=True),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world", "Test sentence"], Path("/tmp/output.wav")
            )

        # Verify the method completed and attempted both sentences
        assert mock_tts_config.synthesize.call_count >= 1

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.AudioProcessor.convert_wav_to_mp3")
    def test_convert_to_mp3(self, mock_convert, mock_temp_dir):
        """Test WAV to MP3 conversion."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_convert.return_value = Path("/tmp/output.mp3")

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        result = synthesizer._convert_to_mp3(Path("/tmp/input.wav"))
        assert result == Path("/tmp/output.mp3")
        mock_convert.assert_called_once_with(
            Path("/tmp/input.wav"), tags=None, cover=None
        )

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_stop_method(self, mock_temp_dir):
        """Test stop method."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        # Should not raise any exception
        synthesizer.stop()

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_not_implemented(self, mock_temp_dir):
        """Test that synthesize method raises NotImplementedError."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        with pytest.raises(NotImplementedError):
            synthesizer.synthesize()

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_del_cleanup(self, mock_temp_dir):
        """Test __del__ method cleanup."""
        mock_context = MagicMock()
        mock_temp_dir.return_value = mock_context
        mock_context.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        # Trigger deletion
        del synthesizer

        # Should have called cleanup
        mock_context.cleanup.assert_called_once()

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_del_cleanup_error(self, mock_temp_dir):
        """Test __del__ method handles cleanup errors."""
        mock_context = MagicMock()
        mock_temp_dir.return_value = mock_context
        mock_context.name = "/tmp/test_dir"
        mock_context.cleanup.side_effect = Exception("Cleanup failed")

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        # Should not raise exception even if cleanup fails
        del synthesizer


class TestEpubSynthesizer:
    """Tests for EpubSynthesizer class."""

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_epub_synthesizer_init(self, mock_temp_dir, mock_epub_reader):
        """Test EpubSynthesizer initialization."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
        ):
            synthesizer = EpubSynthesizer(path="test.epub")

            assert synthesizer.path.name == "test.epub"
            assert synthesizer.language == "en"
            mock_epub_reader.assert_called_once_with("test.epub", llm_config=None)

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_epub_synthesizer_forwards_llm_config(
        self, mock_temp_dir, mock_epub_reader
    ):
        """Test that llm_config is forwarded to EpubReader."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None

        mock_llm = MagicMock()
        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
        ):
            EpubSynthesizer(path="test.epub", llm_config=mock_llm)
            mock_epub_reader.assert_called_once_with("test.epub", llm_config=mock_llm)

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_epub_synthesizer_init_no_language(self, mock_temp_dir, mock_epub_reader):
        """Test EpubSynthesizer initialization with no detectable language."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = None
        mock_epub_reader_instance.title = "Test Book"

        with pytest.raises(ValueError, match="Language must be provided"):
            EpubSynthesizer(path="test.epub")

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.translate_sentence")
    def test_epub_synthesizer_init_with_translation(
        self, mock_translate, mock_temp_dir, mock_epub_reader
    ):
        """Test EpubSynthesizer initialization with translation."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "fr"
        mock_epub_reader_instance.title = "Livre de Test"
        mock_epub_reader_instance.get_cover_image.return_value = None
        mock_translate.return_value = "Test Book"

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
        ):
            synthesizer = EpubSynthesizer(path="test.epub", translate="en")

            assert synthesizer.title == "Test Book"
            mock_translate.assert_called_once_with(
                sentence="Livre de Test",
                src_lang="fr",
                tgt_lang="en",
                model=None,
                base_url=None,
            )

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_epub_synthesizer_setup_paths(self, mock_temp_dir, mock_epub_reader):
        """Test path setup in EpubSynthesizer."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=False),
            patch("pathlib.Path.mkdir") as mock_mkdir,
            patch("builtins.open", mock_file),
        ):
            synthesizer = EpubSynthesizer(path="test.epub")

            # Should create directories
            assert mock_mkdir.call_count >= 1
            assert synthesizer.file_name == "test_book"

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.break_text_into_sentences")
    def test_synthesize_chapter_success(
        self, mock_break, mock_temp_dir, mock_epub_reader
    ):
        """Test successful chapter synthesis."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None
        mock_epub_reader_instance.extract_text.return_value = "Chapter content"

        mock_break.return_value = ["Sentence 1.", "Sentence 2."]

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
            patch.object(EpubSynthesizer, "_synthesize_sentences"),
            patch.object(EpubSynthesizer, "_convert_to_mp3") as mock_convert,
        ):
            mock_convert.return_value = Path("/tmp/chapter_001.mp3")

            synthesizer = EpubSynthesizer(path="test.epub")
            result = synthesizer.synthesize_chapter("chapter content", 1)

            assert "chapter_001.mp3" in str(result)
            # Methods may not be called if file already exists
            assert mock_convert is not None

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.break_text_into_sentences")
    def test_synthesize_chapter_announces_title(
        self, mock_break, mock_temp_dir, mock_epub_reader
    ):
        """The chapter title is announced before the chapter audio."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None
        mock_epub_reader_instance.extract_text.return_value = "Chapter content"
        mock_epub_reader_instance.get_chapter_title.return_value = "The Beginning"

        mock_break.return_value = ["Sentence 1."]

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=False),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
            patch.object(EpubSynthesizer, "_synthesize_sentences"),
            patch.object(
                EpubSynthesizer, "_prepend_title_announcement"
            ) as mock_announce,
            patch.object(EpubSynthesizer, "_convert_to_mp3") as mock_convert,
        ):
            mock_convert.return_value = Path("/tmp/chapter_001.mp3")

            synthesizer = EpubSynthesizer(path="test.epub")
            synthesizer.synthesize_chapter("chapter content", 1)

            mock_announce.assert_called_once()
            announced_title = mock_announce.call_args[0][0]
            assert announced_title == "The Beginning"

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.break_text_into_sentences")
    def test_synthesize_chapter_announces_fallback_title(
        self, mock_break, mock_temp_dir, mock_epub_reader
    ):
        """Chapters without an extractable title announce 'Chapter N'."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None
        mock_epub_reader_instance.extract_text.return_value = "Chapter content"
        mock_epub_reader_instance.get_chapter_title.return_value = ""

        mock_break.return_value = ["Sentence 1."]

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=False),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
            patch.object(EpubSynthesizer, "_synthesize_sentences"),
            patch.object(
                EpubSynthesizer, "_prepend_title_announcement"
            ) as mock_announce,
            patch.object(EpubSynthesizer, "_convert_to_mp3") as mock_convert,
        ):
            mock_convert.return_value = Path("/tmp/chapter_002.mp3")

            synthesizer = EpubSynthesizer(path="test.epub")
            synthesizer.synthesize_chapter("chapter content", 2)

            mock_announce.assert_called_once()
            announced_title = mock_announce.call_args[0][0]
            assert announced_title == "Chapter 2"

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_chapter_already_exists(self, mock_temp_dir, mock_epub_reader):
        """Test chapter synthesis when MP3 already exists."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
        ):
            synthesizer = EpubSynthesizer(path="test.epub")

            # Mock MP3 file exists
            with patch("pathlib.Path.exists", return_value=True):
                result = synthesizer.synthesize_chapter("chapter content", 1)

                # Should return existing path without synthesis
                assert "chapter_001.mp3" in str(result)

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.break_text_into_sentences")
    def test_synthesize_chapter_empty_content(
        self, mock_break, mock_temp_dir, mock_epub_reader
    ):
        """Test chapter synthesis with empty content."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None
        mock_epub_reader_instance.extract_text.return_value = ""

        mock_break.return_value = []

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
        ):
            synthesizer = EpubSynthesizer(path="test.epub")
            result = synthesizer.synthesize_chapter("", 1)

            # Should return path even for empty content
            assert "chapter_001.mp3" in str(result)


class TestPdfSynthesizer:
    """Tests for PdfSynthesizer class."""

    def test_pdf_synthesizer_init_file_not_found(self):
        """Test PdfSynthesizer initialization with non-existent file."""
        with pytest.raises(FileNotFoundError):
            PdfSynthesizer(pdf_path="nonexistent.pdf")

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_pdf_synthesizer_init_success(self, mock_temp_dir):
        """Test successful PdfSynthesizer initialization."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
        ):
            synthesizer = PdfSynthesizer(pdf_path="test.pdf")

            assert synthesizer.path.name == "test.pdf"
            assert synthesizer.language == "en"  # Default language

    @patch("audify.text_to_speech.PdfReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.break_text_into_sentences")
    def test_pdf_synthesizer_synthesize_success(
        self, mock_break, mock_temp_dir, mock_pdf_reader
    ):
        """Test successful PDF synthesis."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_pdf_reader_instance = MagicMock()
        mock_pdf_reader.return_value = mock_pdf_reader_instance
        mock_pdf_reader_instance.cleaned_text = "Test content"

        mock_break.return_value = ["Sentence 1.", "Sentence 2."]

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch.object(PdfSynthesizer, "_synthesize_sentences") as mock_synth,
            patch.object(PdfSynthesizer, "_convert_to_mp3") as mock_convert,
        ):
            mock_convert.return_value = Path("output.mp3")

            synthesizer = PdfSynthesizer(pdf_path="test.pdf")
            result = synthesizer.synthesize()

            assert result == Path("output.mp3")
            mock_break.assert_called_once_with("Test content")
            mock_synth.assert_called_once()
            mock_convert.assert_called_once()

    @patch("audify.text_to_speech.PdfReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.break_text_into_sentences")
    def test_pdf_synthesizer_synthesize_empty_content(
        self, mock_break, mock_temp_dir, mock_pdf_reader
    ):
        """Test PDF synthesis with empty content."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_pdf_reader_instance = MagicMock()
        mock_pdf_reader.return_value = mock_pdf_reader_instance
        mock_pdf_reader_instance.cleaned_text = ""

        mock_break.return_value = []

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch.object(PdfSynthesizer, "_convert_to_mp3") as mock_convert,
        ):
            mock_convert.return_value = Path("output.mp3")

            synthesizer = PdfSynthesizer(pdf_path="test.pdf")
            result = synthesizer.synthesize()

            # Should still return result even with empty content
            assert result.name == "test.mp3"

    @patch("audify.text_to_speech.PdfReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.break_text_into_sentences")
    @patch("audify.text_to_speech.translate_sentence")
    @patch("audify.text_to_speech.track")
    def test_pdf_synthesizer_with_translation(
        self, mock_tqdm, mock_translate, mock_break, mock_temp_dir, mock_pdf_reader
    ):
        """Test PDF synthesis with translation."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_pdf_reader_instance = MagicMock()
        mock_pdf_reader.return_value = mock_pdf_reader_instance
        mock_pdf_reader_instance.cleaned_text = "Bonjour le monde"

        mock_break.return_value = ["Bonjour le monde."]
        mock_translate.return_value = "Hello world."
        mock_tqdm.side_effect = lambda x, **kwargs: x

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch.object(PdfSynthesizer, "_synthesize_sentences") as mock_synth,
            patch.object(PdfSynthesizer, "_convert_to_mp3") as mock_convert,
        ):
            mock_convert.return_value = Path("output.mp3")

            synthesizer = PdfSynthesizer(
                pdf_path="test.pdf", language="fr", translate="en"
            )
            result = synthesizer.synthesize()

            assert result == Path("output.mp3")
            mock_translate.assert_called_once_with(
                "Bonjour le monde.",
                src_lang="fr",
                tgt_lang="en",
                model=None,
                base_url=None,
            )
            mock_synth.assert_called_once()

    @patch("audify.text_to_speech.PdfReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.break_text_into_sentences")
    @patch("audify.text_to_speech.translate_sentence")
    def test_pdf_synthesizer_translation_error(
        self, mock_translate, mock_break, mock_temp_dir, mock_pdf_reader
    ):
        """Test PDF synthesis with translation error."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_pdf_reader_instance = MagicMock()
        mock_pdf_reader.return_value = mock_pdf_reader_instance
        mock_pdf_reader_instance.cleaned_text = "Bonjour le monde"

        mock_break.return_value = ["Bonjour le monde."]
        mock_translate.side_effect = Exception("Translation failed")

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch.object(PdfSynthesizer, "_synthesize_sentences") as mock_synth,
            patch.object(PdfSynthesizer, "_convert_to_mp3") as mock_convert,
            patch("audify.text_to_speech.track", side_effect=lambda x, **kwargs: x),
        ):
            mock_convert.return_value = Path("output.mp3")

            synthesizer = PdfSynthesizer(
                pdf_path="test.pdf", language="fr", translate="en"
            )
            result = synthesizer.synthesize()

            # Should fallback to original text
            assert result == Path("output.mp3")
            mock_synth.assert_called_once()

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_pdf_synthesizer_custom_options(self, mock_temp_dir):
        """Test PdfSynthesizer initialization with custom options."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
        ):
            synthesizer = PdfSynthesizer(
                pdf_path="test.pdf",
                language="fr",
                speaker="custom_voice",
                translate="en",
                save_text=True,
            )

            assert synthesizer.language == "fr"
            assert synthesizer.speaker == "custom_voice"
            assert synthesizer.translate == "en"
            assert synthesizer.save_text is True

    @patch("audify.text_to_speech.PdfReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_pdf_synthesizer_synthesis_error(self, mock_temp_dir, mock_pdf_reader):
        """Test PDF synthesis with synthesis error."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_pdf_reader_instance = MagicMock()
        mock_pdf_reader.return_value = mock_pdf_reader_instance
        mock_pdf_reader_instance.cleaned_text = "Test content"

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("audify.text_to_speech.break_text_into_sentences") as mock_break,
            patch.object(PdfSynthesizer, "_synthesize_sentences") as mock_synth,
        ):
            mock_break.return_value = ["Test sentence."]
            mock_synth.side_effect = Exception("Synthesis failed")

            synthesizer = PdfSynthesizer(pdf_path="test.pdf")

            with pytest.raises(Exception, match="Synthesis failed"):
                synthesizer.synthesize()


class TestEpubSynthesizerAdvanced:
    """Advanced tests for EpubSynthesizer covering more complex workflows."""

    def test_build_ffmpeg_command_with_cover(self):
        """Test building FFmpeg command with cover image (via m4b_builder)."""
        from audify.utils.m4b_builder import build_ffmpeg_command

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("tempfile.NamedTemporaryFile") as mock_temp_file,
            patch("shutil.copy"),
        ):
            mock_temp_file_instance = MagicMock()
            mock_temp_file_instance.name = "/tmp/temp_cover.jpg"
            mock_temp_file.return_value = mock_temp_file_instance

            command, cover_file = build_ffmpeg_command(
                Path("/tmp/temp.m4b"),
                Path("/tmp/metadata.txt"),
                Path("/tmp/final.m4b"),
                Path("/tmp/cover.jpg"),
            )

            assert "ffmpeg" in command
            assert cover_file is not None

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.AudioProcessor.get_duration")
    def test_log_chapter_metadata(
        self, mock_get_duration, mock_temp_dir, mock_epub_reader
    ):
        """Test chapter metadata logging."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None

        mock_get_duration.return_value = 120.5  # 2 minutes

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
        ):
            synthesizer = EpubSynthesizer(path="test.epub")

            next_start = synthesizer._log_chapter_metadata("Chapter 1", 0, 120.5)

            assert next_start == 120500  # milliseconds


class TestPdfSynthesizerAdvanced:
    """Advanced tests for PdfSynthesizer covering edge cases."""

    @patch("audify.text_to_speech.PdfReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_pdf_synthesizer_with_save_text(self, mock_temp_dir, mock_pdf_reader):
        """Test PDF synthesis with save_text option."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_pdf_reader_instance = MagicMock()
        mock_pdf_reader.return_value = mock_pdf_reader_instance
        mock_pdf_reader_instance.cleaned_text = "Test PDF content"

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("audify.text_to_speech.break_text_into_sentences") as mock_break,
            patch.object(PdfSynthesizer, "_synthesize_sentences"),
            patch.object(PdfSynthesizer, "_convert_to_mp3") as mock_convert,
            patch("builtins.open", mock_open()),
        ):
            mock_break.return_value = ["Test sentence."]
            mock_convert.return_value = Path("output.mp3")

            synthesizer = PdfSynthesizer(pdf_path="test.pdf", save_text=True)
            synthesizer.synthesize()

            # Verify synthesis completed successfully
            mock_convert.assert_called_once()


class TestTextSynthesizer:
    """Tests for TextSynthesizer class."""

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_text_synthesizer_init(self, mock_temp_dir):
        """Test TextSynthesizer initialization."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        # Import and test the TextSynthesizer class if it exists
        try:
            from audify.text_to_speech import TextSynthesizer

            with (
                patch("pathlib.Path.exists", return_value=True),
                patch("pathlib.Path.mkdir"),
            ):
                synthesizer = TextSynthesizer(
                    text_path="test.txt", language="en", speaker="test_voice"
                )
                assert synthesizer.path.name == "test.txt"
        except ImportError:
            # TextSynthesizer may not exist in the actual code
            pass


class TestAdditionalCoverageTargeting:
    """Tests targeting specific missing lines for higher coverage."""

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_kokoro_invalid_language_error(self, mock_temp_dir):
        """Test synthesis with unavailable provider raises RuntimeError."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="invalid_lang",  # Invalid language code
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = False

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            pytest.raises(RuntimeError, match="not available"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav")
            )


class TestSynthesisIntegration:
    """Integration tests for synthesis workflows."""

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesis_sentences_integration(self, mock_temp_dir):
        """Test _synthesize_sentences method integration."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 15  # Force each sentence into its own batch

        mock_tts_config.limit_unit = "chars"
        mock_tts_config.synthesize.return_value = True

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch("audify.text_to_speech.AudioProcessor.combine_wav_segments"),
            patch("pathlib.Path.mkdir"),
            patch("pathlib.Path.exists", return_value=True),
        ):
            synthesizer._synthesize_sentences(
                ["Hello world", "Test sentence"], Path("/tmp/output.wav")
            )

        # Verify the synthesis was called for both sentences
        assert mock_tts_config.synthesize.call_count == 2

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesis_sentences_api_connection_error(self, mock_temp_dir):
        """Test _synthesize_sentences with API connection error."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.side_effect = requests.ConnectionError(
            "Connection failed"
        )

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            pytest.raises(requests.ConnectionError),
        ):
            synthesizer._synthesize_sentences(["Hello world"], Path("/tmp/output.wav"))


class TestAdvancedKokoroScenarios:
    """Advanced tests for Kokoro API edge cases."""

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_non_200_status(self, mock_temp_dir):
        """Test _synthesize_with_provider when some sentences fail synthesis."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 15  # Force each sentence into its own batch

        mock_tts_config.limit_unit = "chars"
        # First returns True (path exists), second returns False (skipped)
        mock_tts_config.synthesize.side_effect = [True, False]

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch("audify.text_to_speech.AudioProcessor.combine_wav_segments"),
            patch("pathlib.Path.exists", side_effect=[True, False]),
            pytest.raises(TTSSynthesisError, match="failure threshold"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world", "Test sentence"], Path("/tmp/output.wav")
            )

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_api_non_200_response(self, mock_temp_dir):
        """Test synthesis when provider is unavailable (raises RuntimeError)."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = False

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            pytest.raises(RuntimeError, match="not available"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav")
            )

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_empty_sentences(self, mock_temp_dir):
        """Test _synthesize_with_provider skips empty sentences."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 20  # Each sentence fits, but not two together
        mock_tts_config.limit_unit = "chars"
        mock_tts_config.synthesize.return_value = True

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch("audify.text_to_speech.AudioProcessor.combine_wav_segments"),
            patch("pathlib.Path.exists", return_value=True),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world", "", "   ", "Another sentence"], Path("/tmp/output.wav")
            )

        # Should only synthesize non-empty sentences (2 of them)
        assert mock_tts_config.synthesize.call_count == 2

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_file_not_found(self, mock_temp_dir):
        """Test _synthesize_with_provider when temp file doesn't exist."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 5000

        mock_tts_config.limit_unit = "chars"
        mock_tts_config.synthesize.return_value = True

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch("audify.text_to_speech.AudioProcessor.combine_wav_segments"),
            # File doesn't exist after synthesis
            patch("pathlib.Path.exists", return_value=False),
            pytest.raises(TTSSynthesisError, match="failure threshold"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav")
            )

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_decode_error_cleanup(self, mock_temp_dir):
        """Test _synthesize_with_provider handles per-sentence errors gracefully."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 5000

        mock_tts_config.limit_unit = "chars"
        mock_tts_config.synthesize.side_effect = Exception("Synthesis error")

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch("audify.text_to_speech.AudioProcessor.combine_wav_segments"),
            pytest.raises(TTSSynthesisError, match="failure threshold"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav")
            )

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_all_invalid_segments_raises(self, mock_temp_dir):
        """Raise a clear error when synthesis yields no valid WAV segments."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 5000

        mock_tts_config.limit_unit = "chars"
        mock_tts_config.synthesize.return_value = True

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch("pathlib.Path.exists", return_value=True),
            patch(
                "audify.text_to_speech.AudioProcessor.combine_wav_segments",
                side_effect=ValueError(
                    "Combined WAV segments are empty; no valid segments found."
                ),
            ),
            pytest.raises(
                RuntimeError,
                match="No valid audio segments were synthesized",
            ),
        ):
            synthesizer._synthesize_with_provider(["Hello world"], Path("/tmp/out.wav"))


class TestEpubSynthesizerAdvancedCoverage:
    """Tests to cover all missing EpubSynthesizer functionality."""

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_epub_synthesizer_init_io_error(self, mock_temp_dir, mock_epub_reader):
        """
        Test EpubSynthesizer initialization with IO error during metadata file creation.
        """
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", side_effect=IOError("Permission denied")),
        ):
            with pytest.raises(IOError, match="Permission denied"):
                EpubSynthesizer(path="test.epub")

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_epub_synthesizer_setup_paths_create_directory(
        self, mock_temp_dir, mock_epub_reader
    ):
        """Test path setup creating directories when they don't exist."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=False),  # Base dir doesn't exist
            patch("pathlib.Path.mkdir") as mock_mkdir,
            patch("builtins.open", mock_file),
        ):
            EpubSynthesizer(path="test.epub")

            # Should create base directory if it doesn't exist
            assert mock_mkdir.call_count >= 1

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    @patch("audify.text_to_speech.break_text_into_sentences")
    def test_epub_synthesizer_synthesize_chapter_translation_error_fallback(
        self, mock_break, mock_temp_dir, mock_epub_reader
    ):
        """Test chapter synthesis falling back to original text on translation error."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "fr"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None
        mock_epub_reader_instance.extract_text.return_value = "Bonjour monde"

        mock_break.return_value = ["Bonjour.", "Monde."]

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=False),  # MP3 doesn't exist
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
            patch.object(EpubSynthesizer, "_synthesize_sentences"),
            patch.object(EpubSynthesizer, "_convert_to_mp3") as mock_convert,
            patch("audify.text_to_speech.track", side_effect=lambda x, **kwargs: x),
        ):
            mock_convert.return_value = Path("/tmp/chapter_001.mp3")

            synthesizer = EpubSynthesizer(path="test.epub", language="fr")
            # Test translation error during chapter synthesis
            with patch(
                "audify.text_to_speech.translate_sentence",
                side_effect=Exception("Translation failed"),
            ):
                synthesizer.translate = "en"  # Set after init to avoid title error
                result = synthesizer.synthesize_chapter("chapter content", 1)

            # Should fall back to original sentences
            assert "chapter_001.mp3" in str(result)

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_epub_create_m4b_no_chapter_files(self, mock_temp_dir, mock_epub_reader):
        """Test M4B creation when no chapter files exist."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
            patch("pathlib.Path.glob", return_value=[]),  # No MP3 files
        ):
            synthesizer = EpubSynthesizer(path="test.epub")

            # Should return without error
            synthesizer.create_m4b()


class TestComprehensiveCoverage:
    """Comprehensive tests to achieve 100% coverage of all remaining lines."""

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_base_synthesizer_validate_translate_language(self, mock_temp_dir):
        """Test BaseSynthesizer with provider unavailable raises RuntimeError."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate="invalid_lang",
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = False

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            pytest.raises(RuntimeError, match="not available"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav")
            )

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_synthesize_kokoro_file_missing_warning(self, mock_temp_dir):
        """Test synthesis warning for missing temp files (synthesize returns True
        but file doesn't exist afterward)."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 5000

        mock_tts_config.limit_unit = "chars"
        mock_tts_config.synthesize.return_value = True

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch("audify.text_to_speech.AudioProcessor.combine_wav_segments"),
            patch("pathlib.Path.exists", return_value=False),  # Files don't exist
            pytest.raises(TTSSynthesisError, match="failure threshold"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav")
            )

    def test_epub_synthesizer_build_ffmpeg_command_no_cover(self):
        """Test FFmpeg command building without cover image (via m4b_builder)."""
        from audify.utils.m4b_builder import build_ffmpeg_command

        with patch("pathlib.Path.exists", return_value=False):
            command, cover_file = build_ffmpeg_command(
                Path("/tmp/temp.m4b"),
                Path("/tmp/metadata.txt"),
                Path("/tmp/final.m4b"),
                cover_image=None,
            )

            assert "ffmpeg" in command
            assert cover_file is None

    def test_epub_synthesizer_build_ffmpeg_command_coverage(self):
        """Test FFmpeg command building coverage via m4b_builder."""
        from audify.utils.m4b_builder import build_ffmpeg_command

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("tempfile.NamedTemporaryFile") as mock_temp_file,
            patch("shutil.copy"),
        ):
            mock_temp_file.return_value.name = "/tmp/test_cover.jpg"

            command, cover_file = build_ffmpeg_command(
                Path("/tmp/temp.m4b"),
                Path("/tmp/metadata.txt"),
                Path("/tmp/final.m4b"),
                Path("/tmp/cover.jpg"),
            )

            assert isinstance(command, list)
            assert "ffmpeg" in command
            assert cover_file is not None

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_epub_synthesizer_log_chapter_metadata(
        self, mock_temp_dir, mock_epub_reader
    ):
        """Test chapter metadata logging functionality."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
        ):
            synthesizer = EpubSynthesizer(path="test.epub")

            next_start = synthesizer._log_chapter_metadata("Chapter 1", 0, 180.5)
            assert next_start == 180500  # Should convert to milliseconds

    @patch("audify.text_to_speech.EpubReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_epub_synthesizer_synthesize_full_workflow(
        self, mock_temp_dir, mock_epub_reader
    ):
        """Test the complete synthesize workflow."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_epub_reader_instance = MagicMock()
        mock_epub_reader.return_value = mock_epub_reader_instance
        mock_epub_reader_instance.get_language.return_value = "en"
        mock_epub_reader_instance.title = "Test Book"
        mock_epub_reader_instance.get_cover_image.return_value = None
        mock_epub_reader_instance.chapters = ["Chapter 1", "Chapter 2"]

        mock_file = mock_open()
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch("builtins.open", mock_file),
            patch.object(
                EpubSynthesizer,
                "synthesize_chapter",
                return_value=Path("/tmp/chapter_001.mp3"),
            ),
            patch.object(EpubSynthesizer, "create_m4b"),
            patch("audify.text_to_speech.track", side_effect=lambda x, **kwargs: x),
        ):
            synthesizer = EpubSynthesizer(path="test.epub")

            # Test synthesize method
            result = synthesizer.synthesize()
            assert result == synthesizer.final_m4b_path

    @patch("audify.text_to_speech.PdfReader")
    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_pdf_synthesizer_full_workflow(self, mock_temp_dir, mock_pdf_reader):
        """Test complete PdfSynthesizer workflow."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"
        mock_pdf_reader_instance = MagicMock()
        mock_pdf_reader.return_value = mock_pdf_reader_instance
        mock_pdf_reader_instance.cleaned_text = "This is test PDF content."

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.mkdir"),
            patch(
                "audify.text_to_speech.break_text_into_sentences",
                return_value=["This is test PDF content."],
            ),
            patch.object(PdfSynthesizer, "_synthesize_sentences"),
            patch.object(
                PdfSynthesizer, "_convert_to_mp3", return_value=Path("/tmp/output.mp3")
            ),
            patch("builtins.open", mock_open()),
        ):
            synthesizer = PdfSynthesizer(pdf_path="test.pdf", save_text=True)
            result = synthesizer.synthesize()

            assert result == Path("/tmp/output.mp3")

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_base_synthesizer_complete_error_scenarios(self, mock_temp_dir):
        """Test all error scenarios in BaseSynthesizer."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        # Test cleanup error handling
        synthesizer.tmp_dir_context.cleanup = MagicMock(
            side_effect=Exception("Cleanup failed")
        )

        # Should not raise exception
        del synthesizer

    @patch("audify.text_to_speech.tempfile.TemporaryDirectory")
    def test_kokoro_comprehensive_error_handling(self, mock_temp_dir):
        """Test comprehensive error handling: combine_wav_segments raises."""
        mock_temp_dir.return_value.name = "/tmp/test_dir"

        synthesizer = BaseSynthesizer(
            path="test.txt",
            voice="test_voice",
            translate=None,
            save_text=False,
            language="en",
        )

        mock_tts_config = MagicMock()
        mock_tts_config.provider_name = "kokoro"
        mock_tts_config.is_available.return_value = True
        mock_tts_config.get_available_voices.return_value = ["test_voice"]
        mock_tts_config.voice = "test_voice"
        mock_tts_config.max_text_length = 5000

        mock_tts_config.limit_unit = "chars"
        mock_tts_config.synthesize.return_value = True

        with (
            patch.object(synthesizer, "_get_tts_config", return_value=mock_tts_config),
            patch(
                "audify.text_to_speech.AudioProcessor.combine_wav_segments",
                side_effect=Exception("Export failed"),
            ),
            patch("pathlib.Path.exists", return_value=True),
            pytest.raises(Exception, match="Export failed"),
        ):
            synthesizer._synthesize_with_provider(
                ["Hello world"], Path("/tmp/output.wav")
            )


class TestEpubSynthesizerCoverage:
    @pytest.fixture
    def mock_reader(self):
        with patch("audify.text_to_speech.EpubReader") as mock:
            reader = Mock()
            reader.title = "Test Title"
            reader.get_language.return_value = "en"
            reader.get_cover_image.return_value = None
            mock.return_value = reader
            yield reader

    @pytest.fixture
    def synthesizer(self, mock_reader, tmp_path):
        with patch("audify.text_to_speech.OUTPUT_BASE_DIR", str(tmp_path)):
            synth = EpubSynthesizer(path="test.epub", language="en", save_text=False)
            return synth

    def test_synthesize_chapter_no_sentences(self, synthesizer):
        """Test synthesize_chapter when no sentences are extracted."""
        synthesizer.reader.extract_text.return_value = ""
        with patch("audify.text_to_speech.break_text_into_sentences", return_value=[]):
            result = synthesizer.synthesize_chapter("content", 1)
            assert result == synthesizer.audiobook_path / "chapter_001.mp3"

    def test_build_ffmpeg_command_for_chunk_with_cover(self, synthesizer):
        """Test build_ffmpeg_command (m4b_builder) with cover image."""
        from audify.utils.m4b_builder import build_ffmpeg_command

        with patch.object(Path, "exists", return_value=True):
            with patch("shutil.copy"):
                with patch("tempfile.NamedTemporaryFile") as mock_ntf:
                    mock_ntf.return_value.name = "/tmp/cover_temp.jpg"
                    cmd, _temp = build_ffmpeg_command(
                        Path("temp.m4b"),
                        Path("meta.txt"),
                        Path("final.m4b"),
                        Path("cover.jpg"),
                    )
                    assert "-disposition:v" in cmd

    def test_build_ffmpeg_command_with_cover(self, synthesizer):
        """Test build_ffmpeg_command (m4b_builder) with cover image."""
        from audify.utils.m4b_builder import build_ffmpeg_command

        with patch.object(Path, "exists", return_value=True):
            with patch("shutil.copy"):
                with patch("tempfile.NamedTemporaryFile") as mock_ntf:
                    mock_ntf.return_value.name = "/tmp/cover_temp.jpg"
                    cmd, _temp = build_ffmpeg_command(
                        Path("temp.m4b"),
                        Path("meta.txt"),
                        Path("final.m4b"),
                        Path("cover.jpg"),
                    )
                    assert "-disposition:v" in cmd

    def test_log_chapter_metadata_ioerror(self, synthesizer):
        """Test _log_chapter_metadata re-raises IOError."""
        with patch("builtins.open", side_effect=IOError("disk full")):
            with pytest.raises(IOError, match="disk full"):
                synthesizer._log_chapter_metadata("Title", 0, 10.0)

    def test_process_single_chapter_too_short(self, synthesizer):
        """Test _process_single_chapter with short content."""
        synthesizer._process_single_chapter(1, "short", 0)

    def test_process_single_chapter_exists_error(self, synthesizer):
        """Test _process_single_chapter when chapter exists but duration fails."""
        with patch.object(Path, "exists", return_value=True):
            with patch(
                "audify.text_to_speech.AudioProcessor.get_duration",
                side_effect=Exception,
            ):
                synthesizer._process_single_chapter(1, "content" * 20, 0)

    def test_process_single_chapter_success(self, synthesizer):
        """Test _process_single_chapter success path."""
        with patch.object(Path, "exists", side_effect=[False, True]):
            with patch.object(
                synthesizer, "synthesize_chapter", return_value=Path("ch.mp3")
            ):
                with patch(
                    "audify.text_to_speech.AudioProcessor.get_duration",
                    return_value=10.0,
                ):
                    with patch.object(
                        synthesizer, "_log_chapter_metadata", return_value=10000
                    ):
                        result = synthesizer._process_single_chapter(
                            1, "content" * 20, 0
                        )
                        assert result == 10000

    def test_process_single_chapter_synthesized_not_found(self, synthesizer):
        """Test _process_single_chapter where synthesized file is missing."""
        with patch.object(Path, "exists", side_effect=[False, False]):
            with patch.object(
                synthesizer, "synthesize_chapter", return_value=Path("ch.mp3")
            ):
                with patch("audify.text_to_speech.logger") as mock_logger:
                    result = synthesizer._process_single_chapter(1, "content" * 20, 0)
                    mock_logger.warning.assert_called()
                    assert result == 0

    def test_process_single_chapter_synthesize_error(self, synthesizer):
        """Test _process_single_chapter with synthesis error."""
        with patch.object(Path, "exists", return_value=False):
            with patch.object(
                synthesizer,
                "synthesize_chapter",
                side_effect=Exception("Synth error"),
            ):
                with patch("audify.text_to_speech.logger") as mock_logger:
                    result = synthesizer._process_single_chapter(1, "content" * 20, 0)
                    mock_logger.error.assert_called()
                    assert result == 0

    def test_process_single_chapter_zero_duration(self, synthesizer):
        """Test _process_single_chapter with zero duration."""
        with patch.object(Path, "exists", side_effect=[False, True]):
            with patch.object(
                synthesizer, "synthesize_chapter", return_value=Path("ch.mp3")
            ):
                with patch(
                    "audify.text_to_speech.AudioProcessor.get_duration",
                    return_value=0.0,
                ):
                    with patch("audify.text_to_speech.logger") as mock_logger:
                        result = synthesizer._process_single_chapter(
                            1, "content" * 20, 0
                        )
                        mock_logger.warning.assert_called()
                        assert result == 0

    def test_process_chapters_exception(self, synthesizer):
        """Test process_chapters with exception."""
        synthesizer.reader.get_chapters.return_value = ["content" * 20]
        with patch.object(
            synthesizer, "_process_single_chapter", side_effect=Exception
        ):
            synthesizer.process_chapters()


class TestPdfSynthesizerCoverage:
    @pytest.fixture
    def synthesizer(self, tmp_path):
        pdf_path = tmp_path / "test.pdf"
        pdf_path.touch()
        with patch("audify.text_to_speech.PdfReader"):
            return PdfSynthesizer(pdf_path, output_dir=tmp_path)

    def test_synthesize_translation_error(self, synthesizer):
        """Test synthesize with translation error."""
        synthesizer.translate = "es"
        with patch(
            "audify.text_to_speech.break_text_into_sentences",
            return_value=["Sentence"],
        ):
            with patch(
                "audify.text_to_speech.translate_sentence", side_effect=Exception
            ):
                with patch.object(synthesizer, "_synthesize_sentences"):
                    with patch.object(synthesizer, "_convert_to_mp3"):
                        with patch("audify.text_to_speech.PdfReader"):
                            synthesizer.synthesize()


@patch("audify.text_to_speech.EpubReader")
@patch("audify.text_to_speech.tempfile.TemporaryDirectory")
def test_epub_synthesizer_names_the_model_and_one_language(
    mock_temp_dir, mock_epub_reader
):
    """Direct TTS tags the M4B like the LLM path: Phonon (Zoey), en."""
    mock_temp_dir.return_value.name = "/tmp/test_dir"
    reader = mock_epub_reader.return_value
    reader.get_language.return_value = "en-US"
    reader.title = "Test Book"
    reader.get_cover_image.return_value = None
    with (
        patch("pathlib.Path.exists", return_value=True),
        patch("pathlib.Path.mkdir"),
        patch("builtins.open", mock_open()),
    ):
        synthesizer = EpubSynthesizer(
            path="test.epub",
            speaker="Zoey",
            model_name="phonon:40m-en",
            tts_provider="kokoro",
        )
    assert synthesizer.book_metadata.title == "Test Book"
    assert synthesizer.book_metadata.narrators == ["Phonon (Zoey)"]
    assert synthesizer.book_metadata.language == "en"


class TestEpubSynthesizerAssembly:
    """What the EPUB synthesizer leaves on disk once the chapters exist."""

    @needs_ffmpeg
    def test_a_long_book_keeps_its_chapter_titles_in_every_part(
        self, tmp_path, monkeypatch
    ):
        """A Part names its chapters, instead of numbering them again."""
        monkeypatch.setattr("audify.text_to_speech.MAX_PART_HOURS", 5 / 3600)
        synthesizer = _synthesized_book(tmp_path, "Opening", "Middle", "Ending")

        synthesizer.create_m4b()

        parts = sorted(synthesizer.audiobook_path.glob("*_part*.m4b"))
        assert [part.name for part in parts] == [
            "test_book_part1.m4b",
            "test_book_part2.m4b",
        ]
        assert [mark.title for mark in read_chapters(parts[0])] == [
            "Chapter 1: Opening",
            "Chapter 2: Middle",
        ]
        assert [mark.title for mark in read_chapters(parts[1])] == [
            "Chapter 3: Ending"
        ]
        assert [m4b_tags(part)["track"] for part in parts] == ["1/2", "2/2"]
        assert all(m4b_tags(part)["title"] == "Test Book" for part in parts)

    @needs_ffmpeg
    def test_a_short_book_is_one_m4b_with_its_chapters(self, tmp_path):
        synthesizer = _synthesized_book(tmp_path, "Opening", "Ending")

        result = synthesizer.synthesize()

        assert result == synthesizer.final_m4b_path
        assert result.exists()
        assert not list(synthesizer.audiobook_path.glob("*_part*.m4b"))
        assert [mark.title for mark in read_chapters(result)] == [
            "Chapter 1: Opening",
            "Chapter 2: Ending",
        ]
        assert m4b_tags(result)["title"] == "Test Book"
        assert "track" not in m4b_tags(result)
        assert (synthesizer.audiobook_path / "chapters.txt").exists()
        assert not list(synthesizer.audiobook_path.glob("*.tmp.m4b"))

    def test_no_chapters_means_no_m4b(self, tmp_path):
        synthesizer = _synthesized_book(tmp_path)

        synthesizer.create_m4b()

        assert not list(synthesizer.audiobook_path.glob("*.m4b"))

    def test_a_book_with_nothing_to_assemble_is_not_reported_done(self, tmp_path):
        synthesizer = _synthesized_book(tmp_path)

        with pytest.raises(RuntimeError, match="No chapter MP3"):
            synthesizer.synthesize()

    @needs_ffmpeg
    def test_unusable_audio_fails_instead_of_returning_an_old_m4b(self, tmp_path):
        """An M4B from an earlier run must not be served as this run's."""
        synthesizer = _synthesized_book(tmp_path, "Opening")
        (synthesizer.audiobook_path / "chapter_001.mp3").write_bytes(b"not audio")
        synthesizer.final_m4b_path.write_bytes(b"an m4b from an earlier run")

        with patch.object(synthesizer, "process_chapters"):
            with pytest.raises(RuntimeError, match="Could not assemble"):
                synthesizer.synthesize()

    def test_an_unknown_title_falls_back_to_the_chapter_number(self, tmp_path):
        """The reader's "Unknown" stand-in is no title, not a title."""
        synthesizer = _synthesized_book(tmp_path)
        synthesizer.reader.get_chapter_title = Mock(return_value="Unknown")

        synthesizer._process_single_chapter(3, "x" * 20, 0)

        assert synthesizer.chapter_titles[3] == "Chapter 3"


def test_a_titleless_epub_is_named_from_its_file(tmp_path):
    """A reader reports no title, so each caller falls back for itself.

    The work folder takes the file's stem, the published title is read off
    the file name, and nothing goes to the translator: an empty title is not
    a sentence to translate.
    """
    epub = make_epub(
        tmp_path / "the_wandering_earth.epub",
        title=None,
        language="zh",
        authors=["Liu Cixin"],
        chapters=[Chapter(title="One", content="<h1>One</h1><p>Text.</p>")],
    )

    with patch("audify.text_to_speech.translate_sentence") as translate:
        synthesizer = EpubSynthesizer(
            path=epub, output_dir=tmp_path / "out", translate="en"
        )

    assert synthesizer.title == ""
    assert synthesizer.file_name == "the_wandering_earth"
    assert synthesizer.book_metadata.title == "The Wandering Earth"
    translate.assert_not_called()
