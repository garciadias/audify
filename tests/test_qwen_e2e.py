"""Retry and recovery tests for Qwen TTS synthesis.

These drive ``QwenTTSConfig.synthesize`` through a ``requests.post`` double,
so they cover the retry policy (transport errors, 4xx, truncated bodies)
without a socket and without sleeping. The pipeline level tests that need a
real server live in ``tests/integration/test_qwen_e2e_http.py``.
"""

from unittest.mock import MagicMock, patch

from audify.utils.api_config import QwenTTSConfig
from tests.fixtures.audio import wav_bytes

WAV_BYTES = wav_bytes()


class TestQwenRetryBehavior:
    """Tests for retry and recovery logic in Qwen TTS synthesis."""

    @patch("audify.utils.api_config.requests.post")
    def test_synthesize_retries_on_timeout(self, mock_post, tmp_path):
        """Synthesis should retry on timeout then succeed."""
        import requests

        # First call times out, second succeeds
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = WAV_BYTES
        mock_post.side_effect = [
            requests.exceptions.Timeout("read timeout"),
            mock_response,
        ]

        config = QwenTTSConfig(
            voice="Vivian",
            language="en",
            base_url="http://fake:8890",
        )

        output_path = tmp_path / "timeout_retry.wav"
        # Patch time.sleep so the test doesn't actually wait
        with patch("time.sleep"):
            success = config.synthesize("Hello timeout", output_path)

        assert success is True
        assert output_path.exists()
        assert mock_post.call_count == 2

    @patch("audify.utils.api_config.requests.post")
    def test_synthesize_retries_on_connection_error(self, mock_post, tmp_path):
        """Synthesis should retry on connection error then succeed."""
        import requests

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = WAV_BYTES
        mock_post.side_effect = [
            requests.exceptions.ConnectionError("Connection refused"),
            requests.exceptions.ConnectionError("Connection refused"),
            mock_response,
        ]

        config = QwenTTSConfig(
            voice="Vivian",
            language="en",
            base_url="http://fake:8890",
        )

        output_path = tmp_path / "conn_retry.wav"
        with patch("time.sleep"):
            success = config.synthesize("Hello connection", output_path)

        assert success is True
        assert mock_post.call_count == 3

    @patch("audify.utils.api_config.requests.post")
    def test_synthesize_fails_after_all_retries_exhausted(self, mock_post, tmp_path):
        """Synthesis should return False after all 5 retries fail."""
        import requests

        mock_post.side_effect = requests.exceptions.ConnectionError(
            "Connection refused"
        )

        config = QwenTTSConfig(
            voice="Vivian",
            language="en",
            base_url="http://fake:8890",
        )

        output_path = tmp_path / "all_fail.wav"
        with patch("time.sleep"):
            success = config.synthesize("Hello fail", output_path)

        assert success is False
        assert not output_path.exists()
        assert mock_post.call_count == 5  # 5 retries (default)

    @patch("audify.utils.api_config.requests.post")
    def test_synthesize_retries_on_client_error(self, mock_post, tmp_path):
        """4xx errors are also retried (server might have been temporarily confused)."""
        import requests

        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.raise_for_status.side_effect = (
            requests.exceptions.HTTPError("400 Bad Request")
        )
        mock_post.return_value = mock_response

        config = QwenTTSConfig(
            voice="Vivian",
            language="en",
            base_url="http://fake:8890",
        )

        output_path = tmp_path / "client_err.wav"
        with patch("time.sleep"):
            success = config.synthesize("Hello 400", output_path)

        assert success is False
        assert mock_post.call_count == 5  # retried all 5 attempts

    @patch("audify.utils.api_config.requests.post")
    def test_synthesize_rejects_tiny_response(self, mock_post, tmp_path):
        """A response smaller than a WAV header should be retried."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b"tiny"
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        config = QwenTTSConfig(
            voice="Vivian",
            language="en",
            base_url="http://fake:8890",
        )

        output_path = tmp_path / "tiny.wav"
        with patch("time.sleep"):
            success = config.synthesize("Hello tiny", output_path)

        assert success is False
        assert mock_post.call_count == 5  # retried all 5 attempts
