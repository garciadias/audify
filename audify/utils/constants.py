import logging
import os
from pathlib import Path

MODULE_PATH = Path(__file__).parents[2].resolve()
OUTPUT_BASE_DIR = MODULE_PATH / "data" / "output"

KEYS_FILE = MODULE_PATH / ".keys"
_keys_config: dict[str, str] = {}

if KEYS_FILE.exists():
    with open(KEYS_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip()
                if key and value:
                    _keys_config[key] = value


def _get_config(key: str, default: str = "") -> str:
    """Get configuration value with priority: env var > .keys file > default."""
    return os.getenv(key, _keys_config.get(key, default))


def _get_first_config(keys: tuple[str, ...], default: str = "") -> str:
    """Return the first non-empty value among *keys*, environment first.

    Used for renamed settings, with the new name first. Every name is looked
    up in the environment before any is looked up in .keys, so an exported
    old name still beats a new name written in .keys (the documented
    env var > .keys > default order).
    """
    for key in keys:
        value = os.getenv(key)
        if value:
            return value
    for key in keys:
        value = _keys_config.get(key)
        if value:
            return value
    return default


# Base URL of the speech API used by the "kokoro" provider: Kokoro-FastAPI by
# default, or any server with the same OpenAI-style /v1/audio/speech shape
# (Ollama's Phonon, Gradium's ptts-openai-server). KOKORO_API_URL is the older
# name and is still read when TTS_API_URL is unset.
TTS_API_BASE_URL = _get_first_config(
    ("TTS_API_URL", "KOKORO_API_URL"), "http://localhost:8887/v1"
)
# Model name sent in each speech request to that endpoint. Kokoro-FastAPI
# accepts "kokoro"; other servers need their own name (e.g. "phonon").
TTS_MODEL = _get_config("TTS_MODEL", "kokoro")
OLLAMA_API_BASE_URL = _get_config("OLLAMA_API_URL", "http://localhost:11434")

DEFAULT_TTS_PROVIDER = _get_config("TTS_PROVIDER", "kokoro")
AVAILABLE_TTS_PROVIDERS = ["kokoro", "openai", "aws", "google", "qwen"]

# Silence inserted after the spoken chapter-title announcement (milliseconds),
# so the listener clearly hears that a new chapter has started.
CHAPTER_TITLE_PAUSE_MS = int(_get_config("CHAPTER_TITLE_PAUSE_MS", "1000"))

OPENAI_API_KEY = _get_config("OPENAI_API_KEY", "")
OPENAI_TTS_MODEL = _get_config("OPENAI_TTS_MODEL", "gpt-4o-mini-tts-2025-03-20")
OPENAI_TTS_VOICE = _get_config("OPENAI_TTS_VOICE", "coral")

AWS_ACCESS_KEY_ID = _get_config("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = _get_config("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION = _get_config("AWS_REGION", "us-east-1")
AWS_POLLY_VOICE = _get_config("AWS_POLLY_VOICE", "Joanna")
AWS_POLLY_ENGINE = _get_config("AWS_POLLY_ENGINE", "neural")

GOOGLE_APPLICATION_CREDENTIALS = _get_config("GOOGLE_APPLICATION_CREDENTIALS", "")
GOOGLE_TTS_VOICE = _get_config("GOOGLE_TTS_VOICE", "en-US-Neural2-F")
GOOGLE_TTS_LANGUAGE_CODE = _get_config("GOOGLE_TTS_LANGUAGE_CODE", "en-US")

# Language-specific Google TTS defaults used when no explicit voice is provided.
GOOGLE_TTS_DEFAULT_VOICE_BY_LANGUAGE = {
    "en": _get_config("GOOGLE_TTS_VOICE_EN", "en-US-Neural2-F"),
    "es": _get_config("GOOGLE_TTS_VOICE_ES", "es-ES-Neural2-F"),
    "fr": _get_config("GOOGLE_TTS_VOICE_FR", "fr-FR-Neural2-E"),
    "de": _get_config("GOOGLE_TTS_VOICE_DE", "de-DE-Neural2-F"),
    "it": _get_config("GOOGLE_TTS_VOICE_IT", "it-IT-Neural2-C"),
    "pt": _get_config("GOOGLE_TTS_VOICE_PT", "pt-BR-Neural2-C"),
    "ja": _get_config("GOOGLE_TTS_VOICE_JA", "ja-JP-Neural2-D"),
    "zh": _get_config("GOOGLE_TTS_VOICE_ZH", "cmn-CN-Neural2-D"),
    "hi": _get_config("GOOGLE_TTS_VOICE_HI", "hi-IN-Neural2-D"),
    "ko": _get_config("GOOGLE_TTS_VOICE_KO", "ko-KR-Neural2-A"),
    "ru": _get_config("GOOGLE_TTS_VOICE_RU", "ru-RU-Wavenet-D"),
    "ar": _get_config("GOOGLE_TTS_VOICE_AR", "ar-XA-Wavenet-D"),
    "nl": _get_config("GOOGLE_TTS_VOICE_NL", "nl-NL-Wavenet-D"),
    "pl": _get_config("GOOGLE_TTS_VOICE_PL", "pl-PL-Wavenet-B"),
    "tr": _get_config("GOOGLE_TTS_VOICE_TR", "tr-TR-Wavenet-B"),
}


QWEN_API_BASE_URL = _get_config("QWEN_API_URL", "http://localhost:8890")
QWEN_TTS_VOICE = _get_config("QWEN_TTS_VOICE", "Vivian")

OLLAMA_DEFAULT_TRANSLATION_MODEL = _get_config("OLLAMA_TRANSLATION_MODEL", "qwen3:30b")
OLLAMA_DEFAULT_MODEL = _get_config("OLLAMA_MODEL", "magistral:24b")

AVAILABLE_LANGUAGES = {
    "Spanish": "es",
    "French": "fr",
    "Hindi": "hi",
    "Italian": "it",
    "Portuguese": "pt",
    "English": "en",
    "Chinese": "zh",
    "Japanese": "ja",
}

LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "pl": "Polish",
    "tr": "Turkish",
    "ru": "Russian",
    "nl": "Dutch",
    "cs": "Czech",
    "ar": "Arabic",
    "zh": "Chinese",
    "hu": "Hungarian",
    "ko": "Korean",
    "ja": "Japanese",
    "hi": "Hindi",
}

LANG_CODES = {
    "es": "e",
    "fr": "f",
    "hi": "h",
    "it": "i",
    "pt": "p",
    "en": "a",
    "zh": "z",
    "ja": "j",
}

DEFAULT_LANGUAGE_LIST = [
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "pl",
    "tr",
    "ru",
    "nl",
    "cs",
    "ar",
    "zh",
    "hu",
    "ko",
    "ja",
    "hi",
]
DEFAULT_SPEAKER = "ef_dora"
DEFAULT_ENGINE = "kokoro"
#: Name of the log file every entry point writes, in its own directory.
DEFAULT_LOG_FILE = "audify.log"

# Longest single M4B Audify writes, in hours. MP4 with AAC can hold far more,
# but about 15 h is the practical ceiling across common audiobook players, so
# longer books are split into Parts with a small safety margin. A Library item
# holds every Part, tagged track n/N, and metadata.json carries one chapter
# list across all of them.
MAX_PART_HOURS = 14.0


def verbose_default() -> bool:
    """Whether a caller that states no verbosity wants records on the console.

    AUDIFY_VERBOSE is read here, with every other setting; audify never
    writes it, so a run cannot leak it to subprocesses or to the next test.
    """
    return _get_config("AUDIFY_VERBOSE", "").strip().lower() in ("1", "true", "yes")


def _log_level_config(name: str, default: int) -> int:
    """Read a log level from setting *name*, or return *default*.

    A level name or a number is accepted; anything else is refused here,
    where it is read, rather than silently becoming the default.
    """
    requested = _get_config(name, "").strip().upper()
    if not requested:
        return default
    if requested.isdigit():
        return int(requested)
    level = logging.getLevelName(requested)
    if isinstance(level, int):
        return level
    raise ValueError(f"{name}={requested} is not a log level name or number")


def log_level_default() -> int:
    """The level a caller that states none gets, from AUDIFY_LOG_LEVEL.

    This is how a run asks for DEBUG (or for WARNING) without a code change.
    It is the level of audify's own loggers; the libraries audify calls have
    their own setting (:func:`third_party_log_level_default`).
    """
    return _log_level_config("AUDIFY_LOG_LEVEL", logging.INFO)


def third_party_log_level_default() -> int:
    """The level of the libraries audify calls, from AUDIFY_THIRD_PARTY_LOG_LEVEL.

    Separate from audify's own level because the two want different answers:
    AUDIFY_LOG_LEVEL=DEBUG asks for audify's reasoning, not for every HTTP
    request header httpx logs. WARNING keeps the log readable; set this to
    DEBUG when the question is what was sent to a provider.
    """
    return _log_level_config("AUDIFY_THIRD_PARTY_LOG_LEVEL", logging.WARNING)


def api_log_file_default() -> str:
    """Where the REST API writes its own log file, from AUDIFY_API_LOG_FILE.

    The server has no work folder to move a log into, and it runs for the
    life of its container, so it names a path of its own instead of leaving
    the log in the temporary directory a command line run starts in. The
    default is the log file name in the working directory, which is what the
    container wrote before; the compose service points it at a volume.
    """
    return _get_config("AUDIFY_API_LOG_FILE", "").strip() or DEFAULT_LOG_FILE
