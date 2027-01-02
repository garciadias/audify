import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

MODULE_PATH = Path(__file__).parents[2].resolve()
OUTPUT_BASE_DIR = MODULE_PATH / "data" / "output"

# The settings file every setting falls back to, and the variable that names a
# different one. The file is read when a setting is asked for, not while this
# module is imported, so a test suite or an application that embeds audify can
# point at its own file (an empty one, to be sure that nothing in the
# machine's own file reaches it).
KEYS_FILE_VARIABLE = "AUDIFY_KEYS_FILE"
DEFAULT_KEYS_FILE = MODULE_PATH / ".keys"


def keys_file() -> Path:
    """The settings file in force: AUDIFY_KEYS_FILE, else the project's own."""
    named = os.getenv(KEYS_FILE_VARIABLE, "").strip()
    return Path(named) if named else DEFAULT_KEYS_FILE


def keys_config() -> dict[str, str]:
    """Every ``NAME=value`` in the settings file; nothing when it is absent.

    Blank lines, comments and lines without a value are skipped. The file is
    parsed on each call: it is a few lines long, and reading it when a setting
    is asked for is what lets AUDIFY_KEYS_FILE be set after audify has been
    imported.
    """
    path = keys_file()
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        key, _, value = line.strip().partition("=")
        key = key.strip()
        value = value.strip()
        if key and value and not key.startswith("#"):
            values[key] = value
    return values


def _get_config(key: str, default: str = "") -> str:
    """Get configuration value with priority: env var > .keys file > default."""
    value = os.getenv(key)
    if value is not None:
        return value
    return keys_config().get(key, default)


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
    from_file = keys_config()
    for key in keys:
        value = from_file.get(key)
        if value:
            return value
    return default


# The settings below are properties of one run, not of the machine: two runs
# on the same machine can reasonably narrate through different endpoints with
# different models. Each is read when a run's settings are built (see
# audify/run_settings.py), so an entry point supplies the default and the run
# carries the value; nothing downstream reads the environment again.


def tts_api_base_url_default() -> str:
    """Base URL of the speech API used by the "kokoro" provider.

    Kokoro-FastAPI by default, or any server with the same OpenAI-style
    /v1/audio/speech shape (Ollama's Phonon, Gradium's ptts-openai-server).
    KOKORO_API_URL is the older name and is still read when TTS_API_URL is
    unset.
    """
    return _get_first_config(
        ("TTS_API_URL", "KOKORO_API_URL"), "http://localhost:8887/v1"
    )


def tts_model_default() -> str:
    """Model name sent in each speech request to that endpoint.

    Kokoro-FastAPI accepts "kokoro"; other servers need their own name
    (e.g. "phonon").
    """
    return _get_config("TTS_MODEL", "kokoro")


def ollama_api_base_url_default() -> str:
    """Base URL of the LLM that writes the Script."""
    return _get_config("OLLAMA_API_URL", "http://localhost:11434")


def ollama_model_default() -> str:
    """The model that writes the Script, when the run names none."""
    return _get_config("OLLAMA_MODEL", "magistral:24b")


def tts_provider_default() -> str:
    """Which speech provider narrates, when the run names none."""
    return _get_config("TTS_PROVIDER", "kokoro")


def stt_base_url_default() -> str:
    """Base URL of the speech-to-text service the fidelity check samples."""
    return _get_config("STT_BASE_URL", "http://localhost:8888")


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

# How much of a chapter's text may be mojibake (non-ASCII, control or
# replacement characters) and how much may be non-alphanumeric before the
# text-quality check calls the extraction garbage. They are thresholds of one
# run, so a book of tables can be read with a different one; the variables of
# the same name supply the default where a run's settings are built.
MOJIBAKE_THRESHOLD = 0.10
NONWORD_RATIO_THRESHOLD = 0.30


def _float_config(key: str, default: float) -> float:
    """A float setting, falling back to *default* when it is not a number."""
    raw = _get_config(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s", key, raw, default)
        return default


def mojibake_threshold_default() -> float:
    """Mojibake fraction a chapter may carry, when the run names none."""
    return _float_config("MOJIBAKE_THRESHOLD", MOJIBAKE_THRESHOLD)


def nonword_ratio_threshold_default() -> float:
    """Non-word fraction a chapter may carry, when the run names none."""
    return _float_config("NONWORD_RATIO_THRESHOLD", NONWORD_RATIO_THRESHOLD)


def _positive_int_config(key: str, default: int) -> int:
    """A count or size setting; anything but a positive whole number warns."""
    raw = _get_config(key, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s", key, raw, default)
        return default
    if value <= 0:
        logger.warning("Invalid %s=%r; using default %s", key, raw, default)
        return default
    return value


# The language a request narrates in when neither it nor the file it carries
# says: English, unless the deployment configures another one. The rule that
# reaches this default (what was asked for, then what the source declares,
# then this) lives in audify/api/language.py.
DEFAULT_LANGUAGE = "en"


def language_default() -> str:
    """The language a caller that names none, and a silent source, get."""
    return _get_config("AUDIFY_DEFAULT_LANGUAGE", DEFAULT_LANGUAGE).strip() or (
        DEFAULT_LANGUAGE
    )


# Largest body the REST API stores, in bytes. Comfortably above the largest
# real EPUB or PDF book (512 MiB) and far below a container filesystem, so one
# request can neither be truncated nor fill the disk.
MAX_UPLOAD_BYTES = 512 * 1024 * 1024


def max_upload_bytes_default() -> int:
    """Largest upload the REST API accepts, from AUDIFY_MAX_UPLOAD_BYTES."""
    return _positive_int_config("AUDIFY_MAX_UPLOAD_BYTES", MAX_UPLOAD_BYTES)


# Word count at which a generated script skips the QA graph's LLM validity
# judge: long enough to be obviously a real narration rather than a summary
# or a refusal. The knob buys or saves LLM calls and decides nothing else;
# the creator's own short chapter warning has a threshold of its own, in
# audify/audiobook_creator.py.
SCRIPT_VALIDITY_MIN_WORDS = int(_get_config("SCRIPT_VALIDITY_MIN_WORDS", "200"))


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
