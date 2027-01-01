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
from audify.utils.constants import OPENAI_TTS_MODEL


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


def _non_object_response(payload):
    """A 200 whose JSON body is exactly *payload*, object or not."""
    response = Mock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    response.json.return_value = payload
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
    def test_default_model_comes_from_the_setting(self, monkeypatch):
        monkeypatch.setenv("TTS_MODEL", "phonon")
        config = KokoroTTSConfig(voice="Zoey")
        assert config.model == "phonon"

    def test_explicit_model_wins(self, monkeypatch):
        monkeypatch.setenv("TTS_MODEL", "kokoro")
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

    def test_factory_passes_model_to_openai(self):
        config = get_tts_config(provider="openai", model="tts-1-hd")
        assert isinstance(config, OpenAITTSConfig)
        assert config.model == "tts-1-hd"

    def test_factory_openai_without_model_uses_its_setting(self):
        config = get_tts_config(provider="openai")
        assert config.model == OPENAI_TTS_MODEL


class TestKokoroRequestErrors:
    """A rejected request should say why, not only "400 Bad Request"."""

    @patch("audify.utils.api_config.requests.post")
    def test_server_message_is_logged(self, mock_post, caplog, tmp_path):
        body = (
            '{"error":{"message":"input must be at most 4096 characters",'
            '"type":"invalid_request_error"}}'
        )
        response = requests.Response()
        response.status_code = 400
        response._content = body.encode()
        response.url = "http://host:31434/v1/audio/speech"
        mock_post.return_value = response

        config = KokoroTTSConfig(
            base_url="http://host:31434/v1/audio",
            voice="Isadora",
            model="phonon:40m-pt",
        )
        with caplog.at_level("WARNING", logger="audify.utils.api_config"):
            assert config.synthesize("x" * 10, tmp_path / "out.wav") is False

        assert "input must be at most 4096 characters" in caplog.text
        assert mock_post.call_count == 1  # a 400 is not retried
        assert "after 1 attempt." in caplog.text


class TestProbeSpeech:
    def _config(self):
        return KokoroTTSConfig(
            base_url="http://host:31434/v1/audio", voice="Isadora", model="phonon"
        )

    def _response(self, status, body=b""):
        response = requests.Response()
        response.status_code = status
        response._content = body
        return response

    @patch("audify.utils.api_config.requests.post")
    def test_audio_means_ok(self, mock_post):
        mock_post.return_value = self._response(200, b"RIFF....WAVE")
        assert self._config().probe_speech() is None
        sent = mock_post.call_args.kwargs["json"]
        assert (sent["model"], sent["voice"]) == ("phonon", "Isadora")

    @patch("audify.utils.api_config.requests.post")
    def test_rejection_reports_the_server_reason(self, mock_post):
        mock_post.return_value = self._response(
            400, b'{"error":{"message":"voice \\"Isadora\\" not found"}}'
        )
        problem = self._config().probe_speech()
        assert "HTTP 400" in problem
        assert "not found" in problem
        assert "'phonon'" in problem

    @patch("audify.utils.api_config.requests.post")
    def test_empty_audio_is_a_failure(self, mock_post):
        mock_post.return_value = self._response(200, b"")
        assert "no audio" in self._config().probe_speech()

    @patch("audify.utils.api_config.time.sleep")
    @patch(
        "audify.utils.api_config.requests.post",
        side_effect=requests.ConnectionError("refused"),
    )
    def test_unreachable_after_retries(self, mock_post, mock_sleep):
        assert "could not be reached" in self._config().probe_speech()
        assert mock_post.call_count == 3

    @patch("audify.utils.api_config.time.sleep")
    @patch("audify.utils.api_config.requests.post")
    def test_transient_failures_are_retried(self, mock_post, mock_sleep):
        mock_post.side_effect = [
            requests.ConnectionError("blip"),
            self._response(503, b"loading"),
            self._response(200, b"RIFF....WAVE"),
        ]
        assert self._config().probe_speech() is None
        assert mock_post.call_count == 3

    @patch("audify.utils.api_config.time.sleep")
    @patch("audify.utils.api_config.requests.post")
    def test_a_4xx_is_not_retried(self, mock_post, mock_sleep):
        mock_post.return_value = self._response(404, b'{"error":{"message":"x"}}')
        assert "HTTP 404" in self._config().probe_speech()
        assert mock_post.call_count == 1


class TestGooglePythonVersionWarningFilter:
    @pytest.mark.parametrize(
        "message",
        [
            "You are using a Python version (3.11.11) which Google will stop "
            "supporting in new releases of google.api_core once it reaches its "
            "end of life (2027-10-04).",
            "You are using a Python version (3.9.0) past its end of life.",
            "You are using a non-supported Python version (3.8.0). Google will "
            "not post any further updates to google.api_core.",
        ],
    )
    def test_every_variant_is_silenced(self, message):
        import warnings

        from audify.utils.api_config import GOOGLE_PYTHON_VERSION_WARNING

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.filterwarnings(
                "ignore", message=GOOGLE_PYTHON_VERSION_WARNING, category=FutureWarning
            )
            warnings.warn(message, FutureWarning, stacklevel=1)
        assert caught == []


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

    @pytest.mark.parametrize("body", [None, ["af_bella"], "af_bella", 7])
    @patch("audify.utils.api_config.requests.get")
    def test_a_voice_list_that_is_not_an_object_is_no_voices(
        self, mock_get, caplog, body
    ):
        """A null, an array or a bare string is an unusable answer, not a crash.

        Reading the voices field straight off the parsed body raised an
        AttributeError out of a method whose callers expect a list.
        """
        mock_get.return_value = _non_object_response(body)
        config = KokoroTTSConfig(base_url="http://host/v1/audio")

        with caplog.at_level("WARNING", logger="audify.utils.api_config"):
            assert config.get_available_voices() == []

        assert "non-object body" in caplog.text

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
    def _clean(self, monkeypatch, tmp_path):
        for name in self.KEYS:
            monkeypatch.delenv(name, raising=False)
        self.keys_file = tmp_path / "run.keys"
        monkeypatch.setenv(constants.KEYS_FILE_VARIABLE, str(self.keys_file))

    def _write_keys(self, **values):
        """Put *values* in the keys file this test reads."""
        self.keys_file.write_text(
            "".join(f"{name}={value}\n" for name, value in values.items())
        )

    def test_new_name_wins(self, monkeypatch):
        monkeypatch.setenv("TTS_API_URL", "http://new:1/v1")
        monkeypatch.setenv("KOKORO_API_URL", "http://old:2/v1")
        assert constants._get_first_config(self.KEYS, "d") == "http://new:1/v1"

    def test_old_name_is_fallback(self, monkeypatch):
        monkeypatch.setenv("KOKORO_API_URL", "http://old:2/v1")
        assert constants._get_first_config(self.KEYS, "d") == "http://old:2/v1"

    def test_old_name_from_keys_file(self):
        self._write_keys(KOKORO_API_URL="http://keys:3/v1")
        assert constants._get_first_config(self.KEYS, "d") == "http://keys:3/v1"

    def test_exported_old_name_beats_new_name_in_keys_file(self, monkeypatch):
        """Adopting .keys.example must not override an exported endpoint."""
        self._write_keys(TTS_API_URL="http://localhost:8887/v1")
        monkeypatch.setenv("KOKORO_API_URL", "http://exported:2/v1")
        assert constants._get_first_config(self.KEYS, "d") == "http://exported:2/v1"

    def test_new_name_wins_within_keys_file(self):
        self._write_keys(
            TTS_API_URL="http://new:1/v1", KOKORO_API_URL="http://old:2/v1"
        )
        assert constants._get_first_config(self.KEYS, "d") == "http://new:1/v1"

    def test_empty_value_falls_through(self, monkeypatch):
        monkeypatch.setenv("TTS_API_URL", "")
        monkeypatch.setenv("KOKORO_API_URL", "http://old:2/v1")
        assert constants._get_first_config(self.KEYS, "d") == "http://old:2/v1"

    def test_default_when_unset(self):
        assert constants._get_first_config(self.KEYS, "d") == "d"


class TestSynthesizerModelWiring:
    def _synth(self, model_name, tts_provider="kokoro", tts_api_base_url=None):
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
                tts_provider=tts_provider,
                tts_api_base_url=tts_api_base_url,
            )

    def test_the_runs_endpoint_reaches_the_tts_config(self):
        """A run narrates through the endpoint it was configured with."""
        synth = self._synth("phonon", tts_api_base_url="http://run:7/v1")

        assert synth._get_tts_config().base_url == "http://run:7/v1/audio"

    def test_an_omitted_endpoint_falls_back_to_the_setting(self, monkeypatch):
        monkeypatch.setenv("TTS_API_URL", "http://late:9/v1")

        assert self._synth("phonon")._get_tts_config().base_url == (
            "http://late:9/v1/audio"
        )

    def test_the_endpoint_is_not_sent_to_another_provider(self):
        """Only the Kokoro-compatible API takes it; OpenAI has its own."""
        config = self._synth(
            None, tts_provider="openai", tts_api_base_url="http://run:7/v1"
        )._get_tts_config()

        assert isinstance(config, OpenAITTSConfig)

    def test_model_name_reaches_tts_config(self):
        config = self._synth("phonon")._get_tts_config()
        assert isinstance(config, KokoroTTSConfig)
        assert config.model == "phonon"

    def test_omitted_model_falls_back_to_the_setting(self, monkeypatch):
        monkeypatch.setenv("TTS_MODEL", "kokoro")
        config = self._synth(None)._get_tts_config()
        assert config.model == "kokoro"

    def test_explicit_model_is_sent_even_if_it_looks_like_the_old_default(
        self, monkeypatch
    ):
        xtts = "tts_models/multilingual/multi-dataset/xtts_v2"
        monkeypatch.setenv("TTS_MODEL", "phonon")
        config = self._synth(xtts)._get_tts_config()
        assert config.model == xtts

    def test_ignored_voice_model_is_reported(self, caplog):
        synth = self._synth("tts-1-hd", tts_provider="openai")
        with caplog.at_level("INFO", logger="audify.text_to_speech"):
            synth._get_tts_config()
        assert "Ignoring --voice-model 'tts-1-hd'" in caplog.text

    def test_default_voice_model_is_not_reported(self, caplog):
        from audify.utils.constants import tts_model_default

        synth = self._synth(tts_model_default(), tts_provider="openai")
        with caplog.at_level("INFO", logger="audify.text_to_speech"):
            synth._get_tts_config()
        assert "Ignoring --voice-model" not in caplog.text

    def test_speech_model_is_not_sent_to_openai(self):
        config = self._synth("kokoro", tts_provider="openai")._get_tts_config()
        assert isinstance(config, OpenAITTSConfig)
        assert config.model == OPENAI_TTS_MODEL
