"""Tests for Qwen TTS API configuration."""

import logging
import os
import socket
import subprocess
import sys
import time
from unittest.mock import Mock, patch

import pytest

from audify.utils.api_config import (
    _DEFAULT_MAX_RETRIES,
    _HEALTH_MAX_RETRY_DELAY,
    QwenTTSConfig,
)


def _free_port() -> int:
    """Return an available TCP port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class TestQwenTTSConfig:
    """Test cases for QwenTTSConfig class."""

    def test_init_defaults(self):
        """Test initialization with default values."""
        config = QwenTTSConfig()
        assert config.provider_name == "qwen"
        assert config.language == "en"
        assert config.timeout == 60
        assert config.base_url == "http://localhost:8890"
        assert config.voice == "Vivian"

    def test_init_custom_values(self):
        """Test initialization with custom values."""
        config = QwenTTSConfig(
            voice="custom_voice",
            language="es",
            base_url="http://custom:8891",
            timeout=120,
        )
        assert config.voice == "custom_voice"
        assert config.language == "es"
        assert config.base_url == "http://custom:8891"
        assert config.timeout == 120

    def test_health_url(self):
        """Test health_url property."""
        config = QwenTTSConfig(base_url="http://test:8890")
        assert config.health_url == "http://test:8890/health"

    def test_tts_url(self):
        """Test tts_url property."""
        config = QwenTTSConfig(base_url="http://test:8890")
        assert config.tts_url == "http://test:8890/tts"

    @patch("audify.utils.api_config.requests.get")
    def test_is_available_true(self, mock_get):
        """Test is_available returns True when API is reachable and healthy."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "healthy", "model_loaded": True}
        mock_get.return_value = mock_response

        config = QwenTTSConfig()
        assert config.is_available() is True

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_is_available_false_on_non_healthy(self, mock_get, mock_sleep):
        """Test is_available returns False when status not healthy."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "unhealthy", "model_loaded": False}
        mock_get.return_value = mock_response

        config = QwenTTSConfig()
        assert config.is_available() is False
        assert mock_get.call_count == config.health_retries

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_is_available_retries_until_healthy(self, mock_get, mock_sleep):
        """Test is_available retries unhealthy responses until healthy."""
        unhealthy = Mock()
        unhealthy.status_code = 200
        unhealthy.json.return_value = {"status": "healthy", "model_loaded": False}

        healthy = Mock()
        healthy.status_code = 200
        healthy.json.return_value = {"status": "healthy", "model_loaded": True}

        mock_get.side_effect = [unhealthy, healthy]

        config = QwenTTSConfig()
        assert config.is_available() is True
        assert mock_get.call_count == 2

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_is_available_false_on_invalid_json(self, mock_get, mock_sleep):
        """Test is_available returns False when health endpoint returns invalid JSON."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.side_effect = ValueError("Invalid JSON")
        mock_get.return_value = mock_response

        config = QwenTTSConfig()
        assert config.is_available() is False
        assert mock_get.call_count == config.health_retries

    @pytest.mark.parametrize("body", [None, [{"status": "healthy"}], "healthy"])
    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_is_available_false_on_a_non_object_body(self, mock_get, mock_sleep, body):
        """A JSON body that is not an object is an unusable answer.

        A null, an array or a bare string parses, so reading the status off
        it used to raise an AttributeError that escaped is_available instead
        of answering False.
        """
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = body
        mock_get.return_value = mock_response

        config = QwenTTSConfig()
        assert config.is_available() is False
        assert mock_get.call_count == config.health_retries

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_is_available_false_on_error(self, mock_get, mock_sleep):
        """Test is_available returns False on request exception."""
        import requests

        mock_get.side_effect = requests.RequestException("Connection error")

        config = QwenTTSConfig()
        assert config.is_available() is False
        assert mock_get.call_count == config.health_retries

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_is_available_false_on_non_200(self, mock_get, mock_sleep):
        """Test is_available returns False on non-200 status."""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = ""
        mock_get.return_value = mock_response

        config = QwenTTSConfig()
        assert config.is_available() is False
        assert mock_get.call_count == config.health_retries

    @pytest.mark.parametrize("status_code", [401, 404])
    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_is_available_stops_on_a_permanent_status(
        self, mock_get, mock_sleep, status_code
    ):
        """A wrong port (404) or a gated endpoint (401) is not retried.

        Those answers will not change, so the probe gives the status to the
        shared retry policy and gives up on the first attempt, where a 503
        keeps retrying.
        """
        mock_response = Mock()
        mock_response.status_code = status_code
        mock_response.text = ""
        mock_get.return_value = mock_response

        config = QwenTTSConfig()
        assert config.is_available() is False
        assert mock_get.call_count == 1
        mock_sleep.assert_not_called()

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_is_available_does_not_retry_programming_errors(
        self, mock_get, mock_sleep
    ):
        """A bug inside the probe escapes instead of being retried."""
        mock_get.side_effect = TypeError("bad argument")

        config = QwenTTSConfig()
        with pytest.raises(TypeError):
            config.is_available()
        assert mock_get.call_count == 1

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_health_probe_backoff_stays_under_its_ceiling(
        self, mock_get, mock_sleep, monkeypatch
    ):
        """A raised QWEN_HEALTH_RETRIES costs seconds, not minutes.

        The probe shares the synthesis retry helper, whose delay doubles on
        every attempt, so it declares a ceiling of its own; without one, eight
        attempts wait over a minute in front of a run the documentation tells
        operators to make more resilient.
        """
        monkeypatch.setenv("QWEN_HEALTH_RETRIES", "8")
        mock_response = Mock()
        mock_response.status_code = 503
        mock_get.return_value = mock_response

        config = QwenTTSConfig()
        assert config.health_retries == 8
        assert config.is_available() is False

        delays = [call.args[0] for call in mock_sleep.call_args_list]
        assert len(delays) == 7
        assert max(delays) <= _HEALTH_MAX_RETRY_DELAY
        assert sum(delays) < 4 * _HEALTH_MAX_RETRY_DELAY * len(delays)

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_health_probe_survives_an_extreme_retry_count(
        self, mock_get, mock_sleep, monkeypatch
    ):
        """A retry count past 1025 still answers False instead of raising.

        The shared backoff doubles its delay once per attempt, so a count
        high enough to push the doubling past the largest float made the
        probe raise out of is_available rather than report the server as
        unavailable.
        """
        import requests

        monkeypatch.setenv("QWEN_HEALTH_RETRIES", "1026")
        mock_get.side_effect = requests.ConnectionError("connection refused")

        config = QwenTTSConfig()
        assert config.health_retries == 1026
        assert config.is_available() is False
        assert mock_get.call_count == 1026

        delays = [call.args[0] for call in mock_sleep.call_args_list]
        assert len(delays) == 1025
        assert max(delays) <= _HEALTH_MAX_RETRY_DELAY

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.get")
    def test_health_probe_exhaustion_is_not_logged_as_an_error(
        self, mock_get, mock_sleep, caplog
    ):
        """A failed preflight is an outcome the run is allowed to tolerate.

        ``AUDIFY_STRICT_TTS_PREFLIGHT=0`` keeps going after it, so the summary
        line is a warning rather than an error.
        """
        import requests

        mock_get.side_effect = requests.ConnectionError("connection refused")

        config = QwenTTSConfig()
        with caplog.at_level(logging.DEBUG, logger="audify.utils.api_config"):
            assert config.is_available() is False

        assert [r.message for r in caplog.records if r.levelno >= logging.ERROR] == []

    def test_get_available_voices(self):
        """Test get_available_voices returns default voice list."""
        config = QwenTTSConfig()
        voices = config.get_available_voices()
        assert voices == ["Vivian"]

    @patch("audify.utils.api_config.requests.post")
    def test_synthesize_success(self, mock_post, tmp_path):
        """Test synthesize creates audio file on success."""
        # Content must be >= 44 bytes (WAV header size) to pass validation
        fake_wav = b"\x00" * 44 + b"fake audio content"
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = fake_wav
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        config = QwenTTSConfig(voice="Vivian", language="en")
        output_path = tmp_path / "output.wav"

        result = config.synthesize("Hello world", output_path)

        assert result is True
        assert output_path.exists()
        assert output_path.read_bytes() == fake_wav

        # Verify request payload
        call_json = mock_post.call_args.kwargs["json"]
        assert call_json["text"] == "Hello world"
        assert call_json["language"] == "Auto"
        assert call_json["speaker"] == "Vivian"

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.post")
    def test_synthesize_api_error(self, mock_post, mock_sleep, tmp_path):
        """Test synthesize returns False on persistent API error."""
        import requests as req

        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = req.HTTPError("500")
        mock_post.return_value = mock_response

        config = QwenTTSConfig()
        output_path = tmp_path / "output.wav"

        result = config.synthesize("Hello world", output_path)

        assert result is False

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.post")
    def test_synthesize_retries_truncated_audio(self, mock_post, mock_sleep, tmp_path):
        """A body too short to be a WAV is retried, then reported as failure."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = b"short"
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        config = QwenTTSConfig()

        result = config.synthesize("Hello world", tmp_path / "output.wav")

        assert result is False
        assert mock_post.call_count == _DEFAULT_MAX_RETRIES

    @patch("time.sleep")
    @patch("audify.utils.api_config.requests.post")
    def test_synthesize_request_exception(self, mock_post, mock_sleep, tmp_path):
        """Test synthesize returns False on persistent request exception."""
        import requests

        mock_post.side_effect = requests.RequestException("Network error")

        config = QwenTTSConfig()
        output_path = tmp_path / "output.wav"

        result = config.synthesize("Hello world", output_path)

        assert result is False


class TestQwenTTSIntegration:
    """Integration tests with actual mock server."""

    @pytest.mark.integration
    def test_qwen_tts_config_with_mock_server(self, tmp_path):
        """Test QwenTTSConfig works with a live mock server."""

        port = _free_port()

        env = os.environ.copy()
        env["QWEN_TTS_MOCK"] = "1"
        env["QWEN_TTS_PORT"] = str(port)

        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        script_path = os.path.join(project_root, "scripts", "qwen_tts_api.py")
        assert os.path.exists(script_path), f"Script not found: {script_path}"

        proc = subprocess.Popen(
            [sys.executable, script_path],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=project_root,
        )

        base_url = f"http://localhost:{port}"
        try:
            config = QwenTTSConfig(base_url=base_url)

            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if config.is_available():
                    break
                if proc.poll() is not None:
                    stderr = (proc.stderr.read() or b"").decode("utf-8", "replace")
                    pytest.fail(f"qwen_tts_api.py exited early: {stderr}")
                time.sleep(0.5)
            else:
                pytest.fail("Mock Qwen server did not become healthy in 30s")

            # Get voices
            voices = config.get_available_voices()
            assert isinstance(voices, list)
            assert len(voices) > 0

            # Test synthesis
            output_path = tmp_path / "test.wav"
            result = config.synthesize("Hello integration test", output_path)
            assert result is True
            assert output_path.exists()
            assert output_path.stat().st_size > 0

        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
