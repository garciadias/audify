"""
Shared API configuration utilities for various external services.

This module consolidates API configuration classes to reduce code duplication
across different modules that interact with external APIs.
"""

import logging
import math
import os
import random
import re
import time
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, List, Optional, TypeVar

import boto3
import litellm
import requests
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionClosedError,
    EndpointConnectionError,
    ReadTimeoutError,
)
from litellm import completion
from litellm import exceptions as litellm_exceptions

from audify.utils.api_keys import key_hint
from audify.utils.constants import (
    AWS_ACCESS_KEY_ID,
    AWS_POLLY_ENGINE,
    AWS_POLLY_VOICE,
    AWS_REGION,
    AWS_SECRET_ACCESS_KEY,
    DEFAULT_SPEAKER,
    GOOGLE_APPLICATION_CREDENTIALS,
    GOOGLE_TTS_DEFAULT_VOICE_BY_LANGUAGE,
    GOOGLE_TTS_LANGUAGE_CODE,
    GOOGLE_TTS_VOICE,
    LANG_CODES,
    OLLAMA_DEFAULT_TRANSLATION_MODEL,
    OPENAI_API_KEY,
    OPENAI_TTS_MODEL,
    OPENAI_TTS_VOICE,
    QWEN_API_BASE_URL,
    QWEN_TTS_VOICE,
    keys_config,
    ollama_api_base_url_default,
    ollama_model_default,
    tts_api_base_url_default,
    tts_model_default,
    tts_provider_default,
)

# google.api_core warns at import time about the running Python's support
# window. Its texts begin "You are using a Python version" (end of life soon,
# or already past it) and "You are using a non-supported Python version";
# filterwarnings matches from the start of the message, so the pattern must
# allow the word in between.
GOOGLE_PYTHON_VERSION_WARNING = r"You are using a .*Python version"

try:
    # Imported here only for exception types, so the notice is noise on every
    # CLI run.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=GOOGLE_PYTHON_VERSION_WARNING,
            category=FutureWarning,
        )
        from google.api_core import exceptions as google_api_exceptions
except ImportError:
    google_api_exceptions = None  # type: ignore[assignment]

# LiteLLM prints a "Give Feedback / Provider List" banner on every exception,
# which buries the real error. Audify logs the exception itself.
litellm.suppress_debug_info = True

logger = logging.getLogger(__name__)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Shared retry helper
# ---------------------------------------------------------------------------

_DEFAULT_MAX_RETRIES = 5
# The preflight probe gives up sooner than synthesis: it only has to tell a
# blip from a server that is down.
_PROBE_MAX_RETRIES = 3
_DEFAULT_RETRY_DELAY = 5.0  # seconds between retries
# A health check is a cheap request in front of a long run, so it starts
# backing off in fractions of a second rather than in the synthesis delay.
_HEALTH_RETRY_DELAY = 0.5
# Ceiling on a single backoff sleep. Synthesis may wait up to a minute between
# attempts, so the doubling has somewhere to go; a preflight probe must stay
# within a couple of seconds however high its retry count is set, so each call
# site declares the ceiling it can afford.
_MAX_RETRY_DELAY = 60.0
_HEALTH_MAX_RETRY_DELAY = 2.0


class ProviderRequestError(RuntimeError):
    """A provider request failed and the retry policy gave up.

    This is the single exception type :func:`_retry_request` raises when
    ``reraise`` is false, so a caller can tell an exhausted request from an
    unrelated ``RuntimeError`` escaping the request function itself.
    """


class ProviderResponseError(ProviderRequestError):
    """The provider answered, but the answer cannot be used.

    A truncated audio body, an unparseable health payload or a server that
    reports its model as not loaded. These are transient, so a call site may
    list this type in ``retry_on``; a bare ``ValueError`` must not be listed,
    because it is usually a programming error and retrying it only delays the
    traceback.
    """


_LITELLM_RETRY_EXCEPTIONS: tuple[type[BaseException], ...] = (
    requests.RequestException,
    litellm_exceptions.APIConnectionError,
    litellm_exceptions.InternalServerError,
    litellm_exceptions.RateLimitError,
    litellm_exceptions.ServiceUnavailableError,
    litellm_exceptions.Timeout,
)

_AWS_RETRY_EXCEPTIONS: tuple[type[BaseException], ...] = (
    EndpointConnectionError,
    ConnectionClosedError,
    ReadTimeoutError,
    BotoCoreError,
    ClientError,
    # Polly answering without an audio stream is a transient answer, not a
    # permanent one: without this the first such response ends the request.
    ProviderResponseError,
)

_google_retry_exceptions: list[type[BaseException]] = [requests.RequestException]
if google_api_exceptions is not None:
    _google_retry_exceptions.extend([
        google_api_exceptions.DeadlineExceeded,
        google_api_exceptions.GoogleAPICallError,
        google_api_exceptions.InternalServerError,
        google_api_exceptions.ResourceExhausted,
        google_api_exceptions.ServiceUnavailable,
        google_api_exceptions.TooManyRequests,
    ])
_GOOGLE_RETRY_EXCEPTIONS: tuple[type[BaseException], ...] = tuple(
    _google_retry_exceptions
)


class LLMAuthenticationError(RuntimeError):
    """The LLM provider rejected the configured credentials.

    Raised instead of being turned into an ``"Error: ..."`` script string:
    every later request would fail the same way, so the run must stop rather
    than save (and narrate) error text as chapter scripts.
    """


_AUTH_ERROR_MARKERS = (
    "authentication fails",
    "authentication_error",
    "invalid api key",
    "invalid x-api-key",
    "incorrect api key",
    "api key not valid",
)


def _is_llm_auth_error(exc: BaseException) -> bool:
    """Return True when *exc* means the API key was rejected.

    Some providers (e.g. DeepSeek) report a bad key as HTTP 400, which LiteLLM
    maps to ``BadRequestError``, so the message is checked as well as the type.
    """
    if isinstance(
        exc,
        (
            litellm_exceptions.AuthenticationError,
            litellm_exceptions.PermissionDeniedError,
        ),
    ):
        return True
    if _extract_status_code(exc) in (401, 403):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _AUTH_ERROR_MARKERS)


def _is_permission_denied(exc: BaseException) -> bool:
    """Return True for a 403: refused, which is not always a bad key."""
    return isinstance(
        exc, litellm_exceptions.PermissionDeniedError
    ) or _extract_status_code(exc) == 403


def _extract_status_code(exc: BaseException) -> Optional[int]:
    """Extract an HTTP-like status code from common exception types."""
    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status

    # ``code`` is where google.api_core puts it: InvalidArgument (400),
    # Unauthenticated (401), PermissionDenied (403) and NotFound (404) all
    # subclass GoogleAPICallError, which the Google adapter retries, so
    # without reading it a permanent error costs the full retry budget.
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def _response_detail(exc: BaseException, limit: int = 300) -> str:
    """Return the server's error message from *exc*'s HTTP response, if any.

    ``requests`` puts only the status line in ``str(exc)``; the reason
    ("input must be at most 4096 characters") is in the body, so a rejected
    request is undiagnosable without it.
    """
    response = getattr(exc, "response", None)
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        return ""
    try:
        message = response.json()["error"]["message"]  # type: ignore[union-attr]
        if isinstance(message, str) and message:
            return f" (server said: {message[:limit]})"
    except (ValueError, KeyError, TypeError):
        pass
    return f" (server said: {text.strip()[:limit]})"


def _is_retriable_botocore_client_error(exc: BaseException) -> bool:
    """Return True only for transient AWS ClientError codes."""
    if not isinstance(exc, ClientError):
        return True

    code = exc.response.get("Error", {}).get("Code", "")
    retriable_codes = {
        "RequestTimeout",
        "RequestTimeoutException",
        "ServiceUnavailable",
        "Throttling",
        "ThrottlingException",
        "TooManyRequestsException",
    }
    return code in retriable_codes


def _compute_backoff_delay(
    retry_delay: float, attempt: int, max_delay: float = _MAX_RETRY_DELAY
) -> float:
    """Compute exponential backoff delay with jitter, capped at *max_delay*.

    The doubling stops as soon as it reaches *max_delay* rather than being
    computed in full and capped afterwards. The exponent is an attempt
    number and the retry count is a setting (``QWEN_HEALTH_RETRIES``), so
    past attempt 1025 the doubled delay no longer fits in a float and
    growing it first raised ``OverflowError`` in place of a sleep at the
    ceiling.
    """
    if retry_delay <= 0:
        return 0.0
    doublings_to_ceiling = math.ceil(
        math.log2(max(max_delay, retry_delay) / retry_delay)
    )
    doublings = min(max(attempt - 1, 0), doublings_to_ceiling)
    exponential = retry_delay * (2**doublings)
    jitter = random.uniform(0, retry_delay)
    return min(exponential + jitter, max_delay)


def _retry_request(
    func: Callable[[], T],
    *,
    api_name: str,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_delay: float = _DEFAULT_RETRY_DELAY,
    max_retry_delay: float = _MAX_RETRY_DELAY,
    reraise: bool = False,
    retry_on: tuple[type[BaseException], ...] = (requests.RequestException,),
    exhaustion_log_level: int = logging.ERROR,
) -> T:
    """Execute *func* with retries on transient HTTP/network failures.

    On each failure the helper waits an exponentially growing number of
    seconds, starting from *retry_delay* and never exceeding
    *max_retry_delay*, before retrying. A caller whose request is cheap (a
    preflight probe) lowers that ceiling so a high ``max_retries`` cannot turn
    into minutes of waiting. After all retries are exhausted the last
    exception is either re-raised (``reraise=True``) or a
    :class:`ProviderRequestError` is raised with a clear message naming the
    API that failed; *exhaustion_log_level* is the level that summary is
    logged at, which a caller allowed to tolerate the failure lowers to
    ``logging.WARNING``.

    Retries are limited to ``retry_on`` exception types, which must be
    transport errors or :class:`ProviderResponseError`. Anything else escapes
    on the first attempt.
    """
    last_exc: Optional[BaseException] = None
    attempts = 0
    for attempt in range(1, max_retries + 1):
        attempts = attempt
        try:
            return func()
        except retry_on as exc:
            status_code = _extract_status_code(exc)
            if (
                status_code is not None
                and 400 <= status_code < 500
                and status_code not in (408, 429)
            ):
                last_exc = exc
                logger.warning(
                    "%s request failed with non-retriable status %d: %s%s",
                    api_name,
                    status_code,
                    exc,
                    _response_detail(exc),
                )
                break

            if isinstance(exc, ClientError) and not _is_retriable_botocore_client_error(
                exc
            ):
                last_exc = exc
                logger.warning(
                    "%s failed with non-retriable AWS error: %s",
                    api_name,
                    exc,
                )
                break

            last_exc = exc
            logger.warning(
                "%s request failed (attempt %d/%d): %s",
                api_name,
                attempt,
                max_retries,
                exc,
            )
            if attempt < max_retries:
                delay = _compute_backoff_delay(retry_delay, attempt, max_retry_delay)
                logger.info("Retrying %s in %.2fs…", api_name, delay)
                time.sleep(delay)

    # All retries exhausted, or a non-retriable error stopped early
    plural = "" if attempts == 1 else "s"
    msg = (
        f"{api_name} failed after {attempts} attempt{plural}. "
        f"Last error: {last_exc}"
    )
    logger.log(exhaustion_log_level, msg)
    if reraise and last_exc is not None:
        raise last_exc
    raise ProviderRequestError(msg) from last_exc


class APIConfig:
    """Base class for API configurations."""

    def __init__(self, base_url: str, timeout: int = 30):
        self.base_url = base_url
        self.timeout = timeout

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(base_url='{self.base_url}', "
            f"timeout={self.timeout})"
        )


def parse_voice_list(voices_data: list) -> List[str]:
    """Return voice names from a ``/audio/voices`` payload.

    Kokoro-FastAPI v0.4.0+ returns objects (``{"id": ..., "name": ...}``);
    older versions and other servers (Phonon's ptts) return plain strings.
    """
    names: List[str] = []
    for voice in voices_data:
        if isinstance(voice, dict):
            name = voice.get("id") or voice.get("name")
            if name:
                names.append(str(name))
        elif voice:
            names.append(str(voice))
    return names


# =============================================================================
# TTS API Abstraction Layer
# =============================================================================


class TTSAPIConfig(ABC):
    """Abstract base class for TTS API configurations.

    This provides a common interface for different TTS providers
    (Kokoro, OpenAI, AWS Polly, Google Cloud TTS).
    """

    def __init__(
        self,
        voice: Optional[str] = None,
        language: str = "en",
        timeout: int = 60,
    ):
        self.voice = voice
        self.language = language
        self.timeout = timeout

    @abstractmethod
    def synthesize(self, text: str, output_path: Path) -> bool:
        """Synthesize text to audio and save to output_path.

        Args:
            text: The text to synthesize.
            output_path: Path where the audio file will be saved (WAV format).

        Returns:
            True if synthesis was successful, False otherwise.
        """
        pass

    @abstractmethod
    def get_available_voices(self) -> List[str]:
        """Get list of available voices for this provider.

        Returns:
            List of voice identifiers.
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the TTS service is available and properly configured.

        Returns:
            True if service is available, False otherwise.
        """
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the name of the TTS provider."""
        pass

    @property
    def max_text_length(self) -> int:
        """Maximum text length for a single synthesis request.

        The unit (characters or bytes) is determined by :attr:`limit_unit`.
        Defaults to 5000. Subclasses can override.
        """
        return 5000

    @property
    def limit_unit(self) -> str:
        """Unit for :attr:`max_text_length`: ``"chars"`` or ``"bytes"``.

        Providers whose APIs enforce a *byte* limit (e.g. Google Cloud TTS,
        AWS Polly) should override this to ``"bytes"`` so the batching layer
        measures text size correctly for multi-byte UTF-8 content.
        """
        return "chars"


class KokoroTTSConfig(TTSAPIConfig):
    """TTS configuration for a Kokoro-compatible speech API.

    Kokoro-FastAPI is the default backend, but any server with the same
    OpenAI-style ``/audio/speech`` shape works: set ``model`` (or the
    ``TTS_MODEL`` environment variable) to the name that server expects,
    e.g. ``phonon`` for Ollama's Phonon TTS.
    """

    def __init__(
        self,
        voice: Optional[str] = None,
        language: str = "en",
        base_url: Optional[str] = None,
        timeout: int = 60,
        model: Optional[str] = None,
    ):
        super().__init__(
            voice=voice or DEFAULT_SPEAKER, language=language, timeout=timeout
        )
        self.base_url = base_url or f"{tts_api_base_url_default()}/audio"
        self.model = model or tts_model_default()
        self._available_voices: Optional[List[str]] = None

    @property
    def provider_name(self) -> str:
        return "kokoro"

    @property
    def max_text_length(self) -> int:
        """Characters per request: the OpenAI speech API's 4096 limit.

        Ollama enforces it ("input must be at most 4096 characters") and
        rejects the base class's 5000-character batches; Kokoro-FastAPI,
        which took 5000, accepts it too.
        """
        return 4096

    @property
    def voices_url(self) -> str:
        """URL for fetching available voices."""
        return f"{self.base_url}/voices"

    @property
    def speech_url(self) -> str:
        """URL for text-to-speech synthesis."""
        return f"{self.base_url}/speech"

    @property
    def models_url(self) -> str:
        """URL of the OpenAI-style model list, a sibling of ``/audio``."""
        root = self.base_url.rstrip("/")
        if root.endswith("/audio"):
            root = root[: -len("/audio")]
        return f"{root}/models"

    def is_available(self) -> bool:
        """Check if the speech API is reachable.

        Not every compatible server lists voices (Ollama has no
        ``/audio/voices``), so the model list counts as proof of life too.
        """
        for url in (self.voices_url, self.models_url):
            try:
                if requests.get(url, timeout=5).status_code == 200:
                    return True
            except requests.RequestException:
                continue
        return False

    def get_available_voices(self) -> List[str]:
        """Get available voice names from the speech API.

        Returns an empty list when the server does not list voices: an
        endpoint that does not exist (404), or a body that is not an object,
        is cached so it is not re-queried.
        """
        if self._available_voices is not None:
            return self._available_voices
        try:
            response = requests.get(self.voices_url, timeout=self.timeout)
            if response.status_code == 404:
                logger.info(
                    f"{self.voices_url} does not list voices; "
                    "skipping voice validation"
                )
                self._available_voices = []
                return self._available_voices
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                # A JSON null or array parses, so reading the voices field off
                # it would raise an AttributeError that no caller of this
                # method expects; it is an answer with no voices in it, like
                # the health probe's non-object body.
                logger.warning(
                    f"{self.voices_url} returned a non-object body: {body!r}"
                )
                self._available_voices = []
                return self._available_voices
            self._available_voices = parse_voice_list(body.get("voices", []))
            return self._available_voices
        except requests.RequestException as e:
            logger.error(f"Failed to fetch Kokoro voices: {e}")
            return []

    def probe_speech(self) -> Optional[str]:
        """Synthesize one short sentence; return None, or why it failed.

        :meth:`is_available` only proves the server answers (its voice or
        model list). This proves the configured model and voice can actually
        speak, so a wrong ``TTS_MODEL`` or voice name is caught before any
        LLM work instead of at the first episode.
        """

        def _post() -> requests.Response:
            response = requests.post(
                self.speech_url,
                json={
                    "model": self.model,
                    "input": "Ok.",
                    "voice": self.voice,
                    "response_format": "wav",
                    "lang_code": LANG_CODES.get(self.language, "a"),
                    "speed": 1.0,
                },
                timeout=self.timeout,
            )
            # A 5xx (a server still loading the model, a restart) is retried
            # like synthesis would retry it; a 4xx is an answer, not retried.
            if response.status_code >= 500:
                response.raise_for_status()
            return response

        try:
            response = _retry_request(
                _post,
                api_name=f"TTS preflight ({self.speech_url})",
                max_retries=_PROBE_MAX_RETRIES,
                reraise=True,
            )
        except requests.RequestException as e:
            return f"{self.speech_url} could not be reached: {e}"
        if response.status_code != 200:
            detail = _response_detail(requests.HTTPError(response=response))
            return (
                f"{self.speech_url} answered HTTP {response.status_code} for "
                f"model {self.model!r}, voice {self.voice!r}{detail}"
            )
        if not response.content:
            return f"{self.speech_url} returned no audio"
        return None

    def synthesize(self, text: str, output_path: Path) -> bool:
        """Synthesize text using Kokoro API."""

        def _do_request() -> bool:
            lang_code = LANG_CODES.get(self.language, "a")
            response = requests.post(
                self.speech_url,
                json={
                    "model": self.model,
                    "input": text,
                    "voice": self.voice,
                    "response_format": "wav",
                    "lang_code": lang_code,
                    "speed": 1.0,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            with open(output_path, "wb") as f:
                f.write(response.content)
            return True

        try:
            return _retry_request(
                _do_request, api_name=f"Kokoro TTS ({self.speech_url})"
            )
        except ProviderRequestError:
            return False


class OpenAITTSConfig(TTSAPIConfig):
    """TTS configuration for OpenAI TTS API."""

    # OpenAI TTS available voices
    AVAILABLE_VOICES = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]

    def __init__(
        self,
        voice: Optional[str] = None,
        language: str = "en",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 60,
    ):
        super().__init__(
            voice=voice or OPENAI_TTS_VOICE,
            language=language,
            timeout=timeout,
        )
        self.api_key = api_key if api_key is not None else OPENAI_API_KEY
        self.model = model if model is not None else OPENAI_TTS_MODEL
        self.base_url = "https://api.openai.com/v1/audio/speech"

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def max_text_length(self) -> int:
        """OpenAI TTS has a 4096-character limit per request."""
        return 4096

    def is_available(self) -> bool:
        """Check if OpenAI API key is configured."""
        return bool(self.api_key)

    def get_available_voices(self) -> List[str]:
        """Return available OpenAI TTS voices."""
        return self.AVAILABLE_VOICES.copy()

    def synthesize(self, text: str, output_path: Path) -> bool:
        """Synthesize text using OpenAI TTS API."""
        if not self.api_key:
            logger.error("OpenAI API key not configured")
            return False

        def _do_request() -> bool:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            data = {
                "model": self.model,
                "input": text,
                "voice": self.voice,
                "response_format": "wav",
            }
            response = requests.post(
                self.base_url,
                headers=headers,
                json=data,
                timeout=self.timeout,
            )
            response.raise_for_status()
            with open(output_path, "wb") as f:
                f.write(response.content)
            return True

        try:
            return _retry_request(_do_request, api_name=f"OpenAI TTS ({self.base_url})")
        except ProviderRequestError:
            return False


class AWSTTSConfig(TTSAPIConfig):
    """TTS configuration for AWS Polly."""

    # Common neural voices by language
    NEURAL_VOICES = {
        "en": [
            "Joanna",
            "Matthew",
            "Ivy",
            "Kendra",
            "Kimberly",
            "Salli",
            "Joey",
            "Justin",
            "Kevin",
            "Ruth",
            "Stephen",
        ],
        "es": ["Lupe", "Pedro", "Mia"],
        "fr": ["Lea", "Remi"],
        "de": ["Vicki", "Daniel"],
        "it": ["Bianca", "Adriano"],
        "pt": ["Camila", "Thiago", "Vitoria", "Ricardo"],
        "ja": ["Takumi", "Kazuha", "Tomoko"],
        "zh": ["Zhiyu"],
        "hi": ["Kajal"],
    }

    def __init__(
        self,
        voice: Optional[str] = None,
        language: str = "en",
        access_key_id: Optional[str] = None,
        secret_access_key: Optional[str] = None,
        region: Optional[str] = None,
        engine: Optional[str] = None,
        timeout: int = 60,
    ):
        super().__init__(
            voice=voice or AWS_POLLY_VOICE,
            language=language,
            timeout=timeout,
        )
        self.access_key_id = access_key_id or AWS_ACCESS_KEY_ID
        self.secret_access_key = secret_access_key or AWS_SECRET_ACCESS_KEY
        self.region = region or AWS_REGION
        self.engine = engine or AWS_POLLY_ENGINE
        self._polly_client = None

    @property
    def provider_name(self) -> str:
        return "aws"

    @property
    def max_text_length(self) -> int:
        """AWS Polly has a 3000-byte limit per synthesis request."""
        return 3000

    @property
    def limit_unit(self) -> str:
        return "bytes"

    def _get_polly_client(self):
        """Get or create AWS Polly client."""
        if self._polly_client is None:
            try:
                self._polly_client = boto3.client(
                    "polly",
                    aws_access_key_id=self.access_key_id,
                    aws_secret_access_key=self.secret_access_key,
                    region_name=self.region,
                )
            except ImportError:
                logger.error(
                    "boto3 is required for AWS Polly. Install with: pip install boto3"
                )
                raise
        return self._polly_client

    def is_available(self) -> bool:
        """Check if AWS credentials are configured."""
        if not self.access_key_id or not self.secret_access_key:
            return False
        try:
            self._get_polly_client()
            return True
        except Exception:
            return False

    def get_available_voices(self) -> List[str]:
        """Get available voices from AWS Polly."""
        try:
            client = self._get_polly_client()
            response = client.describe_voices(Engine=self.engine)
            return [voice["Id"] for voice in response.get("Voices", [])]
        except Exception as e:
            logger.error(f"Failed to fetch AWS Polly voices: {e}")
            # Return default voices for the language
            return self.NEURAL_VOICES.get(self.language, self.NEURAL_VOICES["en"])

    def synthesize(self, text: str, output_path: Path) -> bool:
        """Synthesize text using AWS Polly."""
        text_bytes = len(text.encode("utf-8"))
        if text_bytes > self.max_text_length:
            logger.error(
                f"Text exceeds AWS Polly {self.max_text_length}-byte limit "
                f"({text_bytes} bytes). This is a batching bug."
            )
            return False

        def _do_request() -> bool:
            client = self._get_polly_client()
            response = client.synthesize_speech(
                Text=text,
                OutputFormat="pcm",
                VoiceId=self.voice,
                Engine=self.engine,
                SampleRate="24000",
            )

            if "AudioStream" not in response:
                raise ProviderResponseError("No audio stream in Polly response")

            import contextlib
            import wave

            with contextlib.closing(response["AudioStream"]) as stream:
                pcm_data = stream.read()

            with wave.open(str(output_path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(24000)
                wav_file.writeframes(pcm_data)
            return True

        try:
            return _retry_request(
                _do_request,
                api_name="AWS Polly TTS",
                retry_on=_AWS_RETRY_EXCEPTIONS,
            )
        except ProviderRequestError:
            return False


class GoogleTTSConfig(TTSAPIConfig):
    """TTS configuration for Google Cloud Text-to-Speech."""

    # Common voices by language
    NEURAL_VOICES = {
        "en": [
            "en-US-Neural2-A",
            "en-US-Neural2-C",
            "en-US-Neural2-D",
            "en-US-Neural2-E",
            "en-US-Neural2-F",
            "en-US-Neural2-G",
            "en-US-Neural2-H",
            "en-US-Neural2-I",
            "en-US-Neural2-J",
        ],
        "es": [
            "es-ES-Neural2-A",
            "es-ES-Neural2-B",
            "es-ES-Neural2-C",
            "es-ES-Neural2-D",
            "es-ES-Neural2-E",
            "es-ES-Neural2-F",
        ],
        "fr": [
            "fr-FR-Neural2-A",
            "fr-FR-Neural2-B",
            "fr-FR-Neural2-C",
            "fr-FR-Neural2-D",
            "fr-FR-Neural2-E",
        ],
        "de": [
            "de-DE-Neural2-A",
            "de-DE-Neural2-B",
            "de-DE-Neural2-C",
            "de-DE-Neural2-D",
            "de-DE-Neural2-F",
        ],
        "it": ["it-IT-Neural2-A", "it-IT-Neural2-B", "it-IT-Neural2-C"],
        "pt": ["pt-BR-Neural2-A", "pt-BR-Neural2-B", "pt-BR-Neural2-C"],
        "ja": ["ja-JP-Neural2-B", "ja-JP-Neural2-C", "ja-JP-Neural2-D"],
        "zh": [
            "cmn-CN-Neural2-A",
            "cmn-CN-Neural2-B",
            "cmn-CN-Neural2-C",
            "cmn-CN-Neural2-D",
        ],
        "hi": [
            "hi-IN-Neural2-A",
            "hi-IN-Neural2-B",
            "hi-IN-Neural2-C",
            "hi-IN-Neural2-D",
        ],
    }

    # Language code mapping for Google TTS
    LANGUAGE_CODES = {
        "en": "en-US",
        "es": "es-ES",
        "fr": "fr-FR",
        "de": "de-DE",
        "it": "it-IT",
        "pt": "pt-BR",
        "ja": "ja-JP",
        "zh": "cmn-CN",
        "hi": "hi-IN",
        "ko": "ko-KR",
        "ru": "ru-RU",
        "ar": "ar-XA",
        "nl": "nl-NL",
        "pl": "pl-PL",
        "tr": "tr-TR",
    }

    def __init__(
        self,
        voice: Optional[str] = None,
        language: str = "en",
        credentials_path: Optional[str] = None,
        timeout: int = 60,
    ):
        self._voice_explicit = voice is not None
        resolved_voice = voice or self._resolve_default_voice_for_language(language)
        super().__init__(
            voice=resolved_voice,
            language=language,
            timeout=timeout,
        )
        self.credentials_path = (
            credentials_path or GOOGLE_APPLICATION_CREDENTIALS or None
        )
        self._client = None

    @property
    def provider_name(self) -> str:
        return "google"

    @property
    def max_text_length(self) -> int:
        """Google Cloud TTS enforces a 5000-byte limit per request.

        Use 4800 bytes to leave a safety margin for the space separators
        added when joining batched sentences.
        """
        return 4800

    @property
    def limit_unit(self) -> str:
        return "bytes"

    def _get_language_code(self) -> str:
        """Resolve Google TTS language code, preferring explicit voice locale."""
        voice_language = self._extract_language_code_from_voice(self.voice)
        if self._voice_explicit and voice_language:
            return voice_language
        return self.LANGUAGE_CODES.get(self.language, GOOGLE_TTS_LANGUAGE_CODE)

    @staticmethod
    def _extract_language_code_from_voice(voice: Optional[str]) -> Optional[str]:
        """Extract locale code (e.g., en-US, cmn-CN) from a Google voice name."""
        if not voice:
            return None

        # Handles patterns like en-US-Neural2-F and cmn-CN-Neural2-A.
        match = re.match(r"^([a-z]{2,3}(?:-[A-Za-z]{2,4})?-[A-Za-z]{2,4})-", voice)
        if not match:
            return None

        language_code = match.group(1)
        parts = language_code.split("-")
        if len(parts) == 2:
            return f"{parts[0].lower()}-{parts[1].upper()}"
        return f"{parts[0].lower()}-{parts[1].title()}-{parts[2].upper()}"

    @classmethod
    def _resolve_default_voice_for_language(cls, language: str) -> str:
        """Pick a default voice based on language using configured dictionary."""
        configured_voice = GOOGLE_TTS_DEFAULT_VOICE_BY_LANGUAGE.get(language)
        if configured_voice:
            return configured_voice

        # Backward compatibility fallback for environments that only set
        # a single GOOGLE_TTS_VOICE value.
        configured_voice = GOOGLE_TTS_VOICE
        configured_locale = cls._extract_language_code_from_voice(configured_voice)
        target_locale = cls.LANGUAGE_CODES.get(language, GOOGLE_TTS_LANGUAGE_CODE)

        if configured_locale and configured_locale.lower() == target_locale.lower():
            return configured_voice

        language_defaults = cls.NEURAL_VOICES.get(language)
        if language_defaults:
            fallback_voice = language_defaults[0]
            if configured_locale and configured_locale.lower() != target_locale.lower():
                logger.warning(
                    "Configured Google default voice '%s' does not "
                    "match language '%s'. "
                    "Using '%s' instead.",
                    configured_voice,
                    target_locale,
                    fallback_voice,
                )
            return fallback_voice

        return configured_voice

    def _get_client(self):
        """Get or create Google TTS client."""
        if self._client is None:
            try:
                from google.cloud import texttospeech

                if self.credentials_path:
                    from google.oauth2 import service_account

                    credentials = service_account.Credentials.from_service_account_file(
                        self.credentials_path,
                        scopes=["https://www.googleapis.com/auth/cloud-platform"],
                    )
                    self._client = texttospeech.TextToSpeechClient(
                        credentials=credentials
                    )
                else:
                    self._client = texttospeech.TextToSpeechClient()
            except ImportError:
                logger.error(
                    "google-cloud-texttospeech is required. "
                    "Install with: pip install google-cloud-texttospeech"
                )
                raise
        return self._client

    def is_available(self) -> bool:
        """Check if Google Cloud TTS is properly configured."""
        try:
            self._get_client()
            return True
        except Exception:
            return False

    def get_available_voices(self) -> List[str]:
        """Get available voices from Google Cloud TTS."""
        try:
            client = self._get_client()
            response = client.list_voices(language_code=self._get_language_code())
            return [voice.name for voice in response.voices]
        except Exception as e:
            logger.error(f"Failed to fetch Google TTS voices: {e}")
            # Return default voices for the language
            return self.NEURAL_VOICES.get(self.language, self.NEURAL_VOICES["en"])

    def synthesize(self, text: str, output_path: Path) -> bool:
        """Synthesize text using Google Cloud TTS."""
        text_bytes = len(text.encode("utf-8"))
        if text_bytes > self.max_text_length:
            logger.error(
                f"Text exceeds the Google TTS {self.max_text_length}-byte batch "
                f"limit ({text_bytes} bytes). This is a batching bug."
            )
            return False

        def _do_request() -> bool:
            from google.cloud import texttospeech

            client = self._get_client()

            synthesis_input = texttospeech.SynthesisInput(text=text)
            voice_params = texttospeech.VoiceSelectionParams(
                language_code=self._get_language_code(),
                name=self.voice,
            )
            audio_config = texttospeech.AudioConfig(
                audio_encoding=texttospeech.AudioEncoding.LINEAR16,
                sample_rate_hertz=24000,
            )

            response = client.synthesize_speech(
                input=synthesis_input,
                voice=voice_params,
                audio_config=audio_config,
            )

            with open(output_path, "wb") as f:
                f.write(response.audio_content)
            return True

        try:
            return _retry_request(
                _do_request,
                api_name="Google Cloud TTS",
                retry_on=_GOOGLE_RETRY_EXCEPTIONS,
            )
        except ProviderRequestError:
            return False


# The Qwen3-TTS server publishes no voice list, so the built in speakers are
# hardcoded here. Add new names as the upstream image ships them.
_QWEN_DEFAULT_VOICES: tuple[str, ...] = ("Vivian",)


class QwenTTSConfig(TTSAPIConfig):
    """TTS configuration for Qwen3-TTS API."""

    def __init__(
        self,
        voice: Optional[str] = None,
        language: str = "en",
        base_url: Optional[str] = None,
        timeout: int = 60,
    ):
        super().__init__(
            voice=voice or QWEN_TTS_VOICE,
            language=language,
            timeout=timeout,
        )
        self.base_url = base_url or QWEN_API_BASE_URL
        self._available_voices: Optional[List[str]] = None
        from_file = keys_config()
        self.health_timeout = self._parse_positive_int(
            os.getenv("QWEN_HEALTH_TIMEOUT")
            or from_file.get("QWEN_HEALTH_TIMEOUT", "8"),
            default=8,
        )
        self.health_retries = self._parse_positive_int(
            os.getenv("QWEN_HEALTH_RETRIES")
            or from_file.get("QWEN_HEALTH_RETRIES", "3"),
            default=3,
        )

    @staticmethod
    def _parse_positive_int(raw: str, default: int) -> int:
        """Parse positive integer from env vars with fallback."""
        try:
            value = int(raw)
            return value if value > 0 else default
        except (TypeError, ValueError):
            return default

    @property
    def provider_name(self) -> str:
        return "qwen"

    @property
    def max_text_length(self) -> int:
        """Qwen TTS maximum text length per request."""
        return 5000

    @property
    def health_url(self) -> str:
        """URL for health check."""
        return f"{self.base_url}/health"

    @property
    def tts_url(self) -> str:
        """URL for text-to-speech synthesis."""
        return f"{self.base_url}/tts"

    def is_available(self) -> bool:
        """Check if Qwen-TTS API is reachable and has its model loaded.

        Retries through the shared helper so a blip under load does not read
        as "not available"; a server that answers but reports its model as
        not loaded is treated as transient for the same reason. A status the
        helper judges permanent (a 4xx other than 408 or 429) stops the probe
        on the first attempt.
        """

        def _probe() -> bool:
            response = requests.get(self.health_url, timeout=self.health_timeout)
            if response.status_code != 200:
                # An HTTPError carries the status where _retry_request can
                # read it, so the shared policy stops on a wrong port (404)
                # or a gated endpoint (401) instead of retrying it like a 503.
                raise requests.HTTPError(
                    f"health check returned HTTP {response.status_code}",
                    response=response,
                )
            try:
                data = response.json()
            except ValueError as exc:
                raise ProviderResponseError(
                    f"health check returned invalid JSON: {exc}"
                ) from exc
            if not isinstance(data, dict):
                # A JSON null or array parses, so reading fields off it would
                # raise an AttributeError that no caller of is_available
                # expects; it is an unusable answer like any other.
                raise ProviderResponseError(
                    f"health check returned a non-object body: {data!r}"
                )
            if not (
                data.get("status") == "healthy" and data.get("model_loaded", False)
            ):
                raise ProviderResponseError(f"model not ready: {data}")
            return True

        try:
            return _retry_request(
                _probe,
                api_name=f"Qwen-TTS health check ({self.health_url})",
                max_retries=self.health_retries,
                retry_delay=_HEALTH_RETRY_DELAY,
                max_retry_delay=_HEALTH_MAX_RETRY_DELAY,
                reraise=True,
                retry_on=(requests.RequestException, ProviderResponseError),
                # A failed preflight is an outcome the run may tolerate
                # (AUDIFY_STRICT_TTS_PREFLIGHT=0), so it is not an error.
                exhaustion_log_level=logging.WARNING,
            )
        except requests.exceptions.Timeout:
            logger.warning(
                "Qwen-TTS health check timed out after "
                f"{self.health_retries} attempt(s). "
                f"API may be overloaded or inaccessible at {self.health_url}."
            )
        except requests.exceptions.ConnectionError:
            logger.warning(
                "Qwen-TTS connection failed after "
                f"{self.health_retries} attempt(s). Check if:\n"
                "  - Container/process is running\n"
                "  - Port 8890 is exposed/listening\n"
                f"  - API URL is correct: {self.base_url}"
            )
        except (requests.RequestException, ProviderRequestError) as exc:
            logger.warning(f"Qwen-TTS request failed: {exc}")
        return False

    def get_available_voices(self) -> List[str]:
        """Get available voices for Qwen-TTS.

        Qwen3-TTS supports custom voice cloning, so the server does not
        publish a voice list; this returns the built in speakers.
        """
        return list(_QWEN_DEFAULT_VOICES)

    def synthesize(self, text: str, output_path: Path) -> bool:
        """Synthesize text using Qwen-TTS API."""
        payload = {
            "text": text,
            # Qwen3-TTS detects the language itself; Audify has no per
            # language setting to send.
            "language": "Auto",
            "speaker": self.voice,
            "instruct": None,
        }

        def _do_request() -> bool:
            response = requests.post(
                self.tts_url,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            content = response.content
            if len(content) < 44:
                raise ProviderResponseError(
                    f"Qwen-TTS returned suspiciously small response "
                    f"({len(content)} bytes)"
                )
            with open(output_path, "wb") as f:
                f.write(content)
            return True

        try:
            return _retry_request(
                _do_request,
                api_name=f"Qwen TTS ({self.tts_url})",
                retry_on=(requests.RequestException, ProviderResponseError),
            )
        except ProviderRequestError:
            return False


# Kokoro names a voice <language letter><f|m>_<name>, over the nine languages
# it ships (a, b, e, f, h, i, j, p, z). No other provider can resolve such a
# name, and none of them names its own voices this way: AWS and Qwen
# capitalise (Joanna, Vivian), Google prefixes a locale (pt-BR-Neural2-C) and
# OpenAI uses bare words (coral).
_KOKORO_VOICE_SHAPE = re.compile(r"^[a-z][fm]_")


def is_kokoro_voice(voice: Optional[str]) -> bool:
    """Whether *voice* is a Kokoro voice id, for any of Kokoro's languages."""
    return bool(voice and _KOKORO_VOICE_SHAPE.match(voice))


def get_tts_config(
    provider: Optional[str] = None,
    voice: Optional[str] = None,
    language: str = "en",
    model: Optional[str] = None,
    **kwargs,
) -> TTSAPIConfig:
    """Factory function to get the appropriate TTS configuration.

    Args:
        provider: TTS provider name ("kokoro", "openai", "aws", "google", "qwen").
                  Defaults to the TTS_PROVIDER setting.
        voice: Voice identifier for the provider.
        language: Language code (e.g., "en", "es", "fr").
        model: Model name for the Kokoro-compatible API (defaults to
               ``TTS_MODEL``) or for OpenAI (defaults to
               ``OPENAI_TTS_MODEL``). AWS, Google and Qwen read their own
               settings and ignore it.
        **kwargs: Additional provider-specific arguments.

    Returns:
        TTSAPIConfig instance for the specified provider.

    Raises:
        ValueError: If provider is not supported.
    """
    provider = provider or tts_provider_default()

    # Map Kokoro voices to other providers' voices when needed
    kokoro_to_openai = {
        "af_bella": "nova",  # Female voice
        "af_nicole": "shimmer",  # Female voice
        "af_sarah": "alloy",  # Female voice
        "am_adam": "onyx",  # Male voice
        "am_michael": "echo",  # Male voice
        "bf_emma": "fable",  # British female
        "bf_isabella": "nova",  # British female
        "bm_george": "echo",  # British male
        "bm_lewis": "onyx",  # British male
    }

    if provider == "kokoro":
        return KokoroTTSConfig(voice=voice, language=language, model=model, **kwargs)
    elif provider == "openai":
        # Nine Kokoro voices have an OpenAI counterpart; any other Kokoro
        # voice is dropped, so OpenAI's own default is used.
        if voice and is_kokoro_voice(voice):
            voice = kokoro_to_openai.get(voice)
        return OpenAITTSConfig(voice=voice, language=language, model=model, **kwargs)
    elif provider == "aws":
        # A Kokoro voice means nothing to Polly: use the AWS default.
        if is_kokoro_voice(voice):
            voice = None
        return AWSTTSConfig(voice=voice, language=language, **kwargs)
    elif provider == "google":
        # A Kokoro voice means nothing to Google: use its default for the
        # language.
        if is_kokoro_voice(voice):
            voice = None
        return GoogleTTSConfig(voice=voice, language=language, **kwargs)
    elif provider == "qwen":
        # A Kokoro voice means nothing to Qwen: use the Qwen default.
        if is_kokoro_voice(voice):
            voice = None
        return QwenTTSConfig(voice=voice, language=language, **kwargs)
    else:
        raise ValueError(
            f"Unsupported TTS provider: {provider}. "
            f"Available providers: kokoro, openai, aws, google, qwen"
        )


class CommercialAPIConfig(APIConfig):
    """Configuration for commercial LLM APIs (DeepSeek, Claude, GPT-4, Gemini).

    Uses LiteLLM to provide unified interface to commercial APIs.
    Model format: 'api:provider/model' (e.g., 'api:deepseek-chat')
    API keys are loaded from .keys file, api_keys module, or environment variables.
    """

    # Map of shortened names to full LiteLLM provider/model formats
    MODEL_MAPPINGS = {
        "deepseek-chat": "deepseek/deepseek-chat",
        "deepseek-reasoner": "deepseek/deepseek-reasoner",
        "deepseekr1": "deepseek/deepseek-reasoner",
        "claude": "anthropic/claude-3-5-sonnet-20241022",
        "claude-sonnet": "anthropic/claude-3-5-sonnet-20241022",
        "claude-opus": "anthropic/claude-3-opus-20240229",
        "gpt-4": "openai/gpt-4-turbo-preview",
        "gpt-4-turbo": "openai/gpt-4-turbo-preview",
        "gpt-4o": "openai/gpt-4o",
        "gemini": "gemini/gemini-2.0-flash-exp",
        "gemini-pro": "gemini/gemini-pro",
        "gemini-flash": "gemini/gemini-2.0-flash-exp",
    }

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        timeout: int = 600,
    ):
        """Initialize commercial API config.

        Args:
            model: Model identifier (e.g., 'deepseek-chat', 'claude-3-sonnet')
            api_key: API key for the service. If None, will try to get from
                api_keys module or environment
            timeout: Request timeout in seconds
        """
        super().__init__(base_url="", timeout=timeout)

        # Strip 'api:' prefix if present
        if model.startswith("api:"):
            model = model[4:]

        # Store original model name for API key lookups (before mapping)
        original_model = model

        # Map shortened names to full provider/model format
        self.model = self.MODEL_MAPPINGS.get(model, model)
        self.api_key = api_key

        # Also load any additional keys from .keys file
        self._load_api_keys_to_env()

        # If no API key provided, try to load from api_keys module
        if not self.api_key:
            try:
                from audify.utils.api_keys import get_api_key

                # Map model prefixes to API key names
                if "deepseek" in original_model.lower():
                    self.api_key = get_api_key("DEEPSEEK")
                elif "claude" in original_model.lower():
                    self.api_key = get_api_key("ANTHROPIC") or get_api_key("CLAUDE")
                elif (
                    "gpt" in original_model.lower()
                    or "openai" in original_model.lower()
                ):
                    self.api_key = get_api_key("OPENAI")
                elif "gemini" in original_model.lower():
                    self.api_key = get_api_key("GOOGLE") or get_api_key("GEMINI")

                if not self.api_key:
                    logger.warning(f"No API key found for model {model}")
            except ImportError:
                logger.warning("Could not import api_keys module")

        # Set API key as environment variable for LiteLLM
        if self.api_key:
            if "deepseek" in original_model.lower():
                os.environ["DEEPSEEK_API_KEY"] = self.api_key
            elif "claude" in original_model.lower():
                os.environ["ANTHROPIC_API_KEY"] = self.api_key
            elif "gpt" in original_model.lower() or "openai" in original_model.lower():
                os.environ["OPENAI_API_KEY"] = self.api_key
            elif "gemini" in original_model.lower():
                os.environ["GOOGLE_API_KEY"] = self.api_key

    def _load_api_keys_to_env(self) -> None:
        """Load API keys from .keys file into environment variables."""
        # Map of possible key names in .keys to environment variable names
        key_mappings = {
            "DEEPSEEK_API_KEY": "DEEPSEEK_API_KEY",
            "DEEPSEEK": "DEEPSEEK_API_KEY",
            "ANTHROPIC_API_KEY": "ANTHROPIC_API_KEY",
            "ANTHROPIC": "ANTHROPIC_API_KEY",
            "CLAUDE": "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY": "OPENAI_API_KEY",
            "OPENAI": "OPENAI_API_KEY",
            "GEMINI_API_KEY": "GEMINI_API_KEY",
            "GEMINI": "GEMINI_API_KEY",
            "GOOGLE_API_KEY": "GEMINI_API_KEY",
            "GOOGLE": "GEMINI_API_KEY",
        }

        from_file = keys_config()
        for key_name, env_var in key_mappings.items():
            if key_name in from_file and not os.getenv(env_var):
                os.environ[env_var] = from_file[key_name]

    def generate(
        self,
        prompt: Optional[str] = None,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        temperature: float = 0.8,
        top_p: float = 0.9,
        num_ctx: int = 8 * 4096,
        repeat_penalty: float = 1.05,
        seed: Optional[int] = None,
        top_k: int = 60,
        num_predict: int = 4096,
    ) -> str:
        """Generate text using commercial API via LiteLLM.

        Args:
            prompt: Legacy parameter for single user message (deprecated)
            system_prompt: System role message (instructions/context)
            user_prompt: User role message (actual content to process)
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            num_ctx: Context window size (ignored for most commercial APIs)
            repeat_penalty: Penalty for repeating tokens (ignored for most)
            seed: Random seed for reproducibility
            top_k: Top-k sampling parameter (ignored for most)
            num_predict: Maximum tokens to generate

        Returns:
            Generated text content
        """
        # Build messages array
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if user_prompt:
            messages.append({"role": "user", "content": user_prompt})
        elif prompt:
            # Legacy support: single prompt goes to user role
            messages.append({"role": "user", "content": prompt})

        if not messages:
            raise ValueError("Must provide either prompt or user_prompt")

        def _do_request() -> str:
            resp = completion(
                model=self.model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=num_predict,
                seed=seed,
                request_timeout=self.timeout,
                num_retries=0,
            )
            return resp.choices[0].message.content

        try:
            return _retry_request(
                _do_request,
                api_name=f"Commercial LLM API ({self.model})",
                reraise=True,
                retry_on=_LITELLM_RETRY_EXCEPTIONS,
            )
        except Exception as exc:
            if _is_llm_auth_error(exc):
                tail = f" (key {key_hint(self.api_key)})" if self.api_key else ""
                if _is_permission_denied(exc):
                    # 403 is also what a proxy, firewall or regional block
                    # returns, so do not claim the key is the cause.
                    lead = (
                        f"{self.model} refused the request (HTTP 403). Usually "
                        f"the API key{tail} is not allowed this model, but a "
                        "proxy, firewall or regional block returns 403 too. "
                        "If the key is right, check the network path. "
                    )
                else:
                    lead = f"{self.model} rejected the API key{tail}. "
                raise LLMAuthenticationError(
                    lead + "Check the provider "
                    "key in your environment and in .keys; an exported "
                    "environment variable takes precedence over .keys. "
                    f"Provider message: {exc}"
                ) from exc
            raise


class OllamaAPIConfig(APIConfig):
    """Configuration for Ollama LLM API."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 600,
    ):
        base_url = base_url or ollama_api_base_url_default()
        super().__init__(base_url, timeout)
        self.model = model or ollama_model_default()

    def generate(
        self,
        prompt: Optional[str] = None,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        temperature: float = 0.8,
        top_p: float = 0.9,
        num_ctx: int = 8 * 4096,
        repeat_penalty: float = 1.05,
        seed: Optional[int] = None,
        top_k: int = 60,
        num_predict: int = 4096,
    ) -> str:
        """Generate text using LiteLLM with Ollama.

        Args:
            prompt: Legacy parameter for single user message (deprecated)
            system_prompt: System role message (instructions/context)
            user_prompt: User role message (actual content to process)
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            num_ctx: Context window size
            repeat_penalty: Penalty for repeating tokens
            seed: Random seed for reproducibility
            top_k: Top-k sampling parameter
            num_predict: Maximum tokens to generate

        Returns:
            Generated text content
        """
        # Build messages array
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if user_prompt:
            messages.append({"role": "user", "content": user_prompt})
        elif prompt:
            # Legacy support: single prompt goes to user role
            messages.append({"role": "user", "content": prompt})

        if not messages:
            raise ValueError("Must provide either prompt or user_prompt")

        def _do_request() -> str:
            resp = completion(
                model=f"ollama/{self.model}",
                messages=messages,
                api_base=self.base_url,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                num_ctx=num_ctx,
                top_k=top_k,
                max_tokens=num_predict,
                repeat_penalty=repeat_penalty,
                request_timeout=self.timeout,
                num_retries=0,
            )
            return resp.choices[0].message.content

        return _retry_request(
            _do_request,
            api_name=f"Ollama LLM ({self.base_url}, {self.model})",
            reraise=True,
            retry_on=_LITELLM_RETRY_EXCEPTIONS,
        )


class OllamaTranslationConfig(OllamaAPIConfig):
    """Configuration for Ollama translation API using LiteLLM."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 600,
    ):
        base_url = base_url or ollama_api_base_url_default()
        model = model or OLLAMA_DEFAULT_TRANSLATION_MODEL
        super().__init__(base_url, model, timeout)

    def translate(self, prompt: str) -> str:
        """Generate translation using LiteLLM with optimized parameters."""
        return self.generate(
            prompt=prompt,
            temperature=0.1,  # Low temperature for consistent translation
            top_p=0.9,
            num_ctx=4096,  # Smaller context for translation
            repeat_penalty=1.0,  # No repeat penalty for translation
            num_predict=2048,  # Shorter responses for translation
        )
