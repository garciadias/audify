#!/usr/bin/env python3
"""
Tests for audify.create_audiobook module.
"""

import logging
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from audify.cli import cli
from audify.convert import get_creator
from audify.run_settings import RunSettings
from tests.fixtures.creators import stub_creator


class TestGetCreator:
    """get_creator picks the creator that reads the source file."""

    def test_get_creator_epub(self, tmp_path):
        """An EPUB run is handed to the EPUB creator, settings and all."""
        settings = RunSettings.for_book(tmp_path / "test.epub", voice="af_bella")

        with patch("audify.convert.AudiobookEpubCreator") as mock_epub_creator:
            creator = get_creator(".epub", settings)

            assert creator == mock_epub_creator.return_value
            mock_epub_creator.assert_called_once_with(settings=settings)

    def test_get_creator_pdf(self, tmp_path):
        """A PDF run is handed to the PDF creator, settings and all."""
        settings = RunSettings.for_book(tmp_path / "test.pdf")

        with patch("audify.convert.AudiobookPdfCreator") as mock_pdf_creator:
            creator = get_creator(".pdf", settings)

            assert creator == mock_pdf_creator.return_value
            mock_pdf_creator.assert_called_once_with(settings=settings)

    def test_get_creator_unsupported_format(self, tmp_path):
        """Test get_creator raises TypeError for unsupported file formats."""
        settings = RunSettings.for_book(tmp_path / "test.txt")

        with pytest.raises(TypeError, match="Unsupported file format '.txt'"):
            get_creator(".txt", settings)


class TestMain:
    """Tests for main CLI function."""

    @pytest.fixture
    def runner(self):
        """Fixture to provide a CliRunner instance."""
        return CliRunner()

    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension")
    @patch("os.get_terminal_size")
    def test_main_epub_success(
        self, mock_terminal_size, mock_get_extension, mock_get_creator, runner, caplog
    ):
        """Test main function with successful EPUB processing."""
        # Setup mocks
        mock_terminal_size.return_value = (80, 24)
        mock_get_extension.return_value = ".epub"

        mock_creator = stub_creator()
        mock_creator.synthesize.return_value = "/path/to/output"
        mock_get_creator.return_value = mock_creator

        with caplog.at_level(logging.INFO):
            with tempfile.NamedTemporaryFile(suffix=".epub") as temp_file:
                result = runner.invoke(
                    cli,
                    [
                        "--language",
                        "en",
                        "--voice",
                        "af_bella",
                        "--voice-model",
                        "kokoro",
                        "--translate",
                        "es",
                        "--save-text",
                        "--max-chapters",
                        "5",
                        "--confirm",
                        "--verbose",
                        temp_file.name,
                    ],
                )

        assert result.exit_code == 0
        # Log messages are captured by caplog
        assert any(
            "Audiobook creation complete!" in record.message
            for record in caplog.records
        )
        assert any("/path/to/output" in record.message for record in caplog.records)
        mock_creator.synthesize.assert_called_once()

    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension")
    @patch("os.get_terminal_size")
    def test_main_pdf_success(
        self, mock_terminal_size, mock_get_extension, mock_get_creator, runner, caplog
    ):
        """Test main function with successful PDF processing."""
        # Setup mocks
        mock_terminal_size.return_value = (80, 24)
        mock_get_extension.return_value = ".pdf"

        mock_creator = stub_creator()
        mock_creator.synthesize.return_value = "/path/to/output"
        mock_get_creator.return_value = mock_creator

        with caplog.at_level(logging.INFO):
            with tempfile.NamedTemporaryFile(suffix=".pdf") as temp_file:
                result = runner.invoke(
                    cli,
                    [
                        "--language",
                        "fr",
                        "--voice",
                        "custom_voice",
                        "--voice-model",
                        "custom_model",
                        "--verbose",
                        temp_file.name,
                    ],
                )

        assert result.exit_code == 0
        # Log messages are captured by caplog
        assert any(
            "Audiobook creation complete!" in record.message
            for record in caplog.records
        )
        mock_creator.synthesize.assert_called_once()

    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension")
    @patch("os.get_terminal_size")
    def test_main_keyboard_interrupt(
        self, mock_terminal_size, mock_get_extension, mock_get_creator, runner, caplog
    ):
        """Test main function handles KeyboardInterrupt gracefully."""
        # Setup mocks
        mock_terminal_size.return_value = (80, 24)
        mock_get_extension.return_value = ".epub"

        mock_creator = stub_creator()
        mock_creator.synthesize.side_effect = KeyboardInterrupt()
        mock_get_creator.return_value = mock_creator

        with caplog.at_level(logging.INFO):
            with tempfile.NamedTemporaryFile(suffix=".epub") as temp_file:
                result = runner.invoke(cli, ["--verbose", temp_file.name])

        assert result.exit_code == 1
        # Log messages are captured by caplog
        assert any(
            "Audiobook creation cancelled by user." in record.message
            for record in caplog.records
        )

    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension")
    @patch("os.get_terminal_size")
    def test_main_generic_exception(
        self, mock_terminal_size, mock_get_extension, mock_get_creator, runner, caplog
    ):
        """Test main function handles generic exceptions."""
        # Setup mocks
        mock_terminal_size.return_value = (80, 24)
        mock_get_extension.return_value = ".epub"

        mock_creator = stub_creator()
        mock_creator.synthesize.side_effect = Exception("Generic error")
        mock_get_creator.return_value = mock_creator

        with caplog.at_level(logging.ERROR):
            with tempfile.NamedTemporaryFile(suffix=".epub") as temp_file:
                result = runner.invoke(cli, ["--verbose", temp_file.name])

        assert result.exit_code == 1
        # Error messages are captured by caplog
        assert any(
            "Error: Generic error" in record.message for record in caplog.records
        )
        assert any(
            "Please check your configuration and try again." in record.message
            for record in caplog.records
        )

    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension")
    @patch("os.get_terminal_size")
    def test_main_llm_connection_error(
        self, mock_terminal_size, mock_get_extension, mock_get_creator, runner, caplog
    ):
        """Test main function handles LLM connection errors with helpful tips."""
        # Setup mocks
        mock_terminal_size.return_value = (80, 24)
        mock_get_extension.return_value = ".epub"

        mock_creator = stub_creator()
        mock_creator.synthesize.side_effect = Exception(
            "Could not connect to LLM server"
        )
        mock_get_creator.return_value = mock_creator

        with caplog.at_level(logging.ERROR):
            with tempfile.NamedTemporaryFile(suffix=".epub") as temp_file:
                result = runner.invoke(
                    cli, ["--llm-model", "custom-model", "--verbose", temp_file.name]
                )

        assert result.exit_code == 1
        # Error messages are captured by caplog
        assert any(
            "Could not connect to LLM" in record.message for record in caplog.records
        )
        assert any(
            "Make sure Ollama is running:" in record.message
            for record in caplog.records
        )
        assert any("ollama serve" in record.message for record in caplog.records)
        assert any(
            "ollama pull custom-model" in record.message for record in caplog.records
        )

    @patch("audify.cli.get_file_extension")
    @patch("os.get_terminal_size")
    def test_main_configuration_display(
        self, mock_terminal_size, mock_get_extension, runner, caplog
    ):
        """Test main function displays configuration correctly."""
        # Setup mocks
        mock_terminal_size.return_value = (80, 24)
        mock_get_extension.return_value = ".epub"

        with caplog.at_level(logging.INFO):
            with (
                patch("audify.convert.get_creator") as mock_get_creator,
                tempfile.NamedTemporaryFile(suffix=".epub") as temp_file,
            ):
                mock_creator = stub_creator()
                mock_creator.synthesize.return_value = "/path/to/output"
                mock_get_creator.return_value = mock_creator

                result = runner.invoke(
                    cli,
                    [
                        "--language",
                        "fr",
                        "--llm-model",
                        "custom-model",
                        "--translate",
                        "en",
                        "--max-chapters",
                        "10",
                        "--verbose",
                        temp_file.name,
                    ],
                )

        assert result.exit_code == 0
        # Configuration messages are captured by caplog
        assert any(
            f"Source file: {temp_file.name}" in record.message
            for record in caplog.records
        )
        assert any("Language: fr" in record.message for record in caplog.records)
        assert any(
            "LLM Model: custom-model" in record.message for record in caplog.records
        )
        assert any(
            "Translation: fr -> en" in record.message for record in caplog.records
        )
        assert any("Max episodes: 10" in record.message for record in caplog.records)

    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension")
    @patch("os.get_terminal_size")
    def test_main_short_flags_model_mapping(
        self, mock_terminal_size, mock_get_extension, mock_get_creator, runner
    ):
        """Test that -m maps to llm_model and -vm maps to model_name."""
        # Setup mocks
        mock_terminal_size.return_value = (80, 24)
        mock_get_extension.return_value = ".epub"
        mock_creator = stub_creator()
        mock_creator.synthesize.return_value = "/path/to/output"
        mock_get_creator.return_value = mock_creator

        with tempfile.NamedTemporaryFile(suffix=".epub") as temp_file:
            result = runner.invoke(
                cli,
                [
                    "-m",
                    "my-llm-model",
                    "-vm",
                    "my-tts-model",
                    temp_file.name,
                ],
            )

        assert result.exit_code == 0

        # Verify get_creator was called with correct arguments
        settings = mock_get_creator.call_args.args[1]
        assert settings.scripting.llm_model == "my-llm-model"
        assert settings.narration.voice_model == "my-tts-model"

    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension")
    @patch("os.get_terminal_size")
    def test_main_options_after_path_are_parsed(
        self, mock_terminal_size, mock_get_extension, mock_get_creator, runner
    ):
        """Test that options appearing after the path are parsed correctly."""
        mock_terminal_size.return_value = (80, 24)
        mock_get_extension.return_value = ".pdf"

        mock_creator = stub_creator()
        mock_creator.synthesize.return_value = "/path/to/output"
        mock_get_creator.return_value = mock_creator

        with tempfile.NamedTemporaryFile(suffix=".pdf") as temp_file:
            result = runner.invoke(
                cli,
                [
                    temp_file.name,
                    "--tts-provider",
                    "qwen",
                    "--llm-model",
                    "qwen3.6:35b",
                    "--task",
                    "audiobook",
                ],
            )

        assert result.exit_code == 0
        settings = mock_get_creator.call_args.args[1]
        assert settings.narration.tts_provider == "qwen"
        assert settings.scripting.llm_model == "qwen3.6:35b"
        assert settings.scripting.task == "audiobook"

    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension")
    @patch("os.get_terminal_size")
    def test_main_enrich_flag_is_carried_into_the_run(
        self, mock_terminal_size, mock_get_extension, mock_get_creator, runner
    ):
        """--enrich and --no-enrich state the metadata spend explicitly."""
        mock_terminal_size.return_value = (80, 24)
        mock_get_extension.return_value = ".epub"

        asked: list = []
        choices = ((["--enrich"], True), (["--no-enrich"], False), ([], None))
        for flag, expected in choices:
            mock_creator = stub_creator()
            mock_creator.synthesize.return_value = "/path/to/output"
            mock_get_creator.return_value = mock_creator

            with tempfile.NamedTemporaryFile(suffix=".epub") as temp_file:
                result = runner.invoke(cli, [temp_file.name, *flag])

            assert result.exit_code == 0
            settings = mock_get_creator.call_args.args[1]
            asked.append((settings.enrich_metadata, settings.enriches))
            assert settings.enrich_metadata is expected

        # Nothing published, so only the run that asked for it enriches.
        assert asked == [(True, True), (False, False), (None, False)]

    @patch("audify.convert.get_creator")
    @patch("audify.cli.get_file_extension")
    @patch("os.get_terminal_size")
    def test_main_fails_when_output_has_no_audio_artifacts(
        self, mock_terminal_size, mock_get_extension, mock_get_creator, runner
    ):
        """Test CLI returns non-zero when output dir exists but has no audio files."""
        mock_terminal_size.return_value = (80, 24)
        mock_get_extension.return_value = ".pdf"

        with tempfile.TemporaryDirectory() as out_dir:
            output_path = Path(out_dir)
            (output_path / "episodes").mkdir()
            (output_path / "scripts").mkdir()

            mock_creator = stub_creator()
            mock_creator.synthesize.return_value = str(output_path)
            mock_get_creator.return_value = mock_creator

            with tempfile.NamedTemporaryFile(suffix=".pdf") as temp_file:
                result = runner.invoke(cli, [temp_file.name])

        assert result.exit_code == 1
        assert "No audio artifacts were generated" in result.output
