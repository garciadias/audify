"""Tests for the Kokoro-compatible TTS config: model name and voice listing."""

from unittest.mock import Mock, patch

import pytest
import requests

from audify.text_to_speech import BaseSynthesizer
from audify.utils import constants
from audify.utils.api_config import (
    KokoroTTSConfig,
    OpenAITTSConfig,
    get_tts_config,
    parse_voice_list,
)
from audify.utils.constants import DEFAULT_MODEL, OPENAI_TTS_MODEL


def _response(status_code=200, payload=None):
    response = Mock()
    response.status_code = status_code
    response.json.return_value = payload or {}
    if status_code >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(
            f"{status_code} error"
        )
    else:
        response.raise_for_status.return_value = None
    return response


class TestParseVoiceList:
    def test_object_voices_use_id(self):
        voices = [
            {"id": "af_bella", "name": "af_bella", "overall_grade": "A-"},
            {"id": "bf_emma", "name": "Emma"},
        ]
        assert parse_voice_list(voices) == ["af_bella", "bf_emma"]

    def test_object_without_id_falls_back_to_name(self):
        assert parse_voice_list([{"name": "Zoey"}]) == ["Zoey"]

    def test_plain_strings_pass_through(self):
        assert parse_voice_list(["Zoey", "default"]) == ["Zoey", "default"]

    def test_empty_entries_are_dropped(self):
        assert parse_voice_list(["", {}, {"id": ""}, "Zoey"]) == ["Zoey"]


class TestKokoroModelName:
    def test_default_model_comes_from_constant(self):
        with patch("audify.utils.api_config.TTS_MODEL", "phonon"):
            config = KokoroTTSConfig(voice="Zoey")
        assert config.model == "phonon"

    def test_explicit_model_wins(self):
        with patch("audify.utils.api_config.TTS_MODEL", "kokoro"):
            config = KokoroTTSConfig(voice="Zoey", model="phonon:40m-en")
        assert config.model == "phonon:40m-en"

    @patch("audify.utils.api_config.requests.post")
    def test_synthesize_sends_configured_model(self, mock_post, tmp_path):
        mock_post.return_value = _response(200)
        mock_post.return_value.content = b"RIFF"
        config = KokoroTTSConfig(voice="Zoey", model="phonon")

        assert config.synthesize("Hello.", tmp_path / "out.wav")

        payload = mock_post.call_args.kwargs["json"]
        assert payload["model"] == "phonon"
        assert payload["voice"] == "Zoey"

    def test_factory_passes_model_to_kokoro(self):
        config = get_tts_config(provider="kokoro", voice="Zoey", model="phonon")
        assert isinstance(config, KokoroTTSConfig)
        assert config.model == "phonon"

    def test_factory_ignores_model_for_other_providers(self):
        config = get_tts_config(provider="openai", model="phonon")
        assert isinstance(config, OpenAITTSConfig)
        assert config.model == OPENAI_TTS_MODEL


class TestKokoroEndpoints:
    @pytest.mark.parametrize(
        ("base_url", "expected"),
        [
            ("http://host:31434/v1/audio", "http://host:31434/v1/models"),
            ("http://host:31434/v1/audio/", "http://host:31434/v1/models"),
            ("http://host:8880/custom", "http://host:8880/custom/models"),
        ],
    )
    def test_models_url(self, base_url, expected):
        assert KokoroTTSConfig(base_url=base_url).models_url == expected

    @patch("audify.utils.api_config.requests.get")
    def test_voice_objects_are_returned_as_names(self, mock_get):
        mock_get.return_value = _response(
            200, {"voices": [{"id": "af_bella", "name": "af_bella"}]}
        )
        config = KokoroTTSConfig(base_url="http://host/v1/audio")

        voices = config.get_available_voices()

        assert voices == ["af_bella"]
        assert "af_bella" in voices

    @patch("audify.utils.api_config.requests.get")
    def test_missing_voices_endpoint_is_cached_as_empty(self, mock_get):
        mock_get.return_value = _response(404)
        config = KokoroTTSConfig(base_url="http://host/v1/audio")

        assert config.get_available_voices() == []
        assert config.get_available_voices() == []
        assert mock_get.call_count == 1

    @patch("audify.utils.api_config.requests.get")
    def test_transient_voice_error_is_not_cached(self, mock_get):
        mock_get.side_effect = requests.ConnectionError("down")
        config = KokoroTTSConfig(base_url="http://host/v1/audio")

        assert config.get_available_voices() == []
        assert config.get_available_voices() == []
        assert mock_get.call_count == 2

    @patch("audify.utils.api_config.requests.get")
    def test_available_via_voices(self, mock_get):
        mock_get.return_value = _response(200)
        config = KokoroTTSConfig(base_url="http://host/v1/audio")

        assert config.is_available()
        mock_get.assert_called_once()

    @patch("audify.utils.api_config.requests.get")
    def test_available_via_models_when_voices_missing(self, mock_get):
        """Ollama answers /v1/models but has no /v1/audio/voices."""
        mock_get.side_effect = lambda url, **kwargs: _response(
            200 if url.endswith("/models") else 404
        )
        config = KokoroTTSConfig(base_url="http://host/v1/audio")

        assert config.is_available()

    @patch("audify.utils.api_config.requests.get")
    def test_unavailable_when_both_fail(self, mock_get):
        mock_get.side_effect = requests.ConnectionError("down")
        config = KokoroTTSConfig(base_url="http://host/v1/audio")

        assert not config.is_available()


class TestTTSEnvNames:
    """TTS_API_URL is the setting; KOKORO_API_URL still works as a fallback."""

    KEYS = ("TTS_API_URL", "KOKORO_API_URL")

    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch):
        for name in self.KEYS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(constants, "_keys_config", {})

    def test_new_name_wins(self, monkeypatch):
        monkeypatch.setenv("TTS_API_URL", "http://new:1/v1")
        monkeypatch.setenv("KOKORO_API_URL", "http://old:2/v1")
        assert constants._get_first_config(self.KEYS, "d") == "http://new:1/v1"

    def test_old_name_is_fallback(self, monkeypatch):
        monkeypatch.setenv("KOKORO_API_URL", "http://old:2/v1")
        assert constants._get_first_config(self.KEYS, "d") == "http://old:2/v1"

    def test_old_name_from_keys_file(self, monkeypatch):
        monkeypatch.setattr(
            constants, "_keys_config", {"KOKORO_API_URL": "http://keys:3/v1"}
        )
        assert constants._get_first_config(self.KEYS, "d") == "http://keys:3/v1"

    def test_empty_value_falls_through(self, monkeypatch):
        monkeypatch.setenv("TTS_API_URL", "")
        monkeypatch.setenv("KOKORO_API_URL", "http://old:2/v1")
        assert constants._get_first_config(self.KEYS, "d") == "http://old:2/v1"

    def test_default_when_unset(self):
        assert constants._get_first_config(self.KEYS, "d") == "d"


class TestSynthesizerModelWiring:
    def _synth(self, model_name):
        with (
            patch("audify.text_to_speech.tempfile.TemporaryDirectory") as tmp,
            patch("pathlib.Path.exists", return_value=False),
            patch("pathlib.Path.mkdir"),
        ):
            tmp.return_value.name = "/tmp/test_dir"
            return BaseSynthesizer(
                path="test.txt",
                voice="Zoey",
                translate=None,
                save_text=False,
                language="en",
                model_name=model_name,
                tts_provider="kokoro",
            )

    def test_model_name_reaches_tts_config(self):
        config = self._synth("phonon")._get_tts_config()
        assert isinstance(config, KokoroTTSConfig)
        assert config.model == "phonon"

    def test_legacy_default_model_falls_back_to_constant(self):
        with patch("audify.utils.api_config.TTS_MODEL", "kokoro"):
            config = self._synth(DEFAULT_MODEL)._get_tts_config()
        assert config.model == "kokoro"
