# Configuration

Audify is configured through environment variables or a `.keys` file.

**Priority**: environment variables > `.keys` file > defaults.

## The `.keys` File

Create a `.keys` file in the project root (or your working directory):

```bash
cp .keys.example .keys
```

The file is read when a setting is asked for, so `AUDIFY_KEYS_FILE` can name a
different one (an application that embeds audify, or a test suite that wants
none of the machine's settings):

```bash
export AUDIFY_KEYS_FILE=/etc/audify/production.keys
```

```ini
# TTS provider (kokoro, openai, aws, google)
TTS_PROVIDER=kokoro

# Speech API for the "kokoro" provider (Kokoro-FastAPI or any server with the
# same OpenAI-style /v1/audio/speech API). KOKORO_API_URL, the older name, is
# still read when TTS_API_URL is unset. An exported variable of either name
# beats either name in .keys.
TTS_API_URL=http://localhost:8887/v1
# Model name sent with each speech request (default: kokoro). Any server with
# the same OpenAI-style /v1/audio/speech API works, e.g. Ollama's Phonon:
#   TTS_API_URL=http://localhost:11434/v1
#   TTS_MODEL=phonon    # then pick a Phonon voice: --voice Zoey
TTS_MODEL=kokoro

# OpenAI TTS
OPENAI_API_KEY=sk-your-key
OPENAI_TTS_MODEL=gpt-4o-mini-tts
OPENAI_TTS_VOICE=coral

# AWS Polly
AWS_ACCESS_KEY_ID=your-key
AWS_SECRET_ACCESS_KEY=your-secret
AWS_REGION=us-east-1
AWS_POLLY_VOICE=Joanna
AWS_POLLY_ENGINE=neural

# Google Cloud TTS
GOOGLE_APPLICATION_CREDENTIALS=/path/to/credentials.json
GOOGLE_TTS_VOICE=en-US-Neural2-F
GOOGLE_TTS_LANGUAGE_CODE=en-US

# Ollama (local LLM)
OLLAMA_API_URL=http://localhost:11434
OLLAMA_MODEL=magistral:24b
OLLAMA_TRANSLATION_MODEL=qwen3:30b

# Commercial LLM API keys
DEEPSEEK=sk-your-deepseek-key
ANTHROPIC=sk-ant-your-anthropic-key
OPENAI=sk-your-openai-key
GEMINI=your-google-api-key
```

:::{warning}
Never commit `.keys` to version control. It is already in `.gitignore`.
:::

## TTS Provider Comparison

| Provider         | Local? | Free? | GPU needed? | Key Features                   |
|------------------|--------|-------|-------------|-------------------------------|
| **Kokoro**       | Yes    | Yes   | Recommended | Fast, low-latency synthesis   |
| **OpenAI**       | No     | No    | No          | High quality, easy setup      |
| **AWS Polly**    | No     | No    | No          | Enterprise, multiple engines  |
| **Google Cloud** | No     | No    | No          | Multilingual, neural voices   |

## Google Cloud TTS Configuration

When using Google Cloud TTS, the default voice is set to **`en-US-Neural2-F`** (English US, Female).

To use different languages or voices, set the environment variables:

```ini
GOOGLE_TTS_VOICE=<voice-id>          # e.g., es-ES-Neural2-A for Spanish
GOOGLE_TTS_LANGUAGE_CODE=<lang-code> # e.g., es-ES for Spanish
```

:::{warning}
**Important:** The voice locale must match the language. If you specify a voice like `en-US-Chirp-HD-F`, you should set `GOOGLE_TTS_LANGUAGE_CODE=en-US`. Mismatched values will cause errors.
:::

## Docker Services

The `docker-compose.yml` provides local services via profiles:

| Service    | Profile  | Port  | Description                           |
|------------|----------|-------|---------------------------------------|
| Kokoro TTS | `kokoro` | 8887  | GPU-accelerated speech synthesis       |
| Ollama     | `ollama` | 11434 | Local LLM for script/translation       |
| Audify API | `api`    | 8000  | REST API (depends on Kokoro & Ollama)  |

```bash
docker compose --profile kokoro --profile ollama up -d  # Start TTS + LLM
docker compose --profile kokoro --profile ollama --profile api up -d  # Include API
docker compose ps         # Check status
docker compose logs -f    # Follow logs
docker compose down       # Stop all services
```

## Supported Languages

English, Spanish, French, German, Italian, Portuguese, Polish, Turkish, Russian, Dutch, Czech, Arabic, Chinese, Hungarian, Korean, Japanese, Hindi.

Translation supports any language pair available in your configured LLM.

## Per-Run Settings

The speech endpoint and model, the provider, the Script LLM, the
speech-to-text service and the two text-quality thresholds are properties of
one run, not of the machine: two runs on the same machine can reasonably
differ in all of them. An entry point (the CLI or the REST API) reads them from
the environment or the keys file when the run starts, and the run then carries
them from end to end.

| Variable | Default | Description |
|----------|---------|-------------|
| `TTS_API_URL` (older name `KOKORO_API_URL`) | `http://localhost:8887/v1` | Speech API of the `kokoro` provider |
| `TTS_MODEL` | `kokoro` | Model name sent with each speech request |
| `TTS_PROVIDER` | `kokoro` | Which provider narrates |
| `OLLAMA_API_URL` | `http://localhost:11434` | LLM that writes the Script |
| `OLLAMA_MODEL` | `magistral:24b` | Model that writes the Script |
| `STT_BASE_URL` | `http://localhost:8888` | Speech-to-text service the fidelity check samples |
| `MOJIBAKE_THRESHOLD` | `0.1` | Fraction of a chapter's characters that may be mojibake before the extraction counts as garbage |
| `NONWORD_RATIO_THRESHOLD` | `0.3` | Fraction that may be non-alphanumeric, likewise |

A threshold that is not a number is refused with a warning and the default is
used. Exporting any of these affects the next run, not a run already under way,
and an application that embeds audify gives each run its own values instead.

## Pipeline Environment Variables

The preflight switches are operator switches rather than properties of a book,
so they apply to everything the process does:

| Variable | Default | Description |
|----------|---------|-------------|
| `AUDIFY_STRICT_TTS_PREFLIGHT` | `0` | Set to `1` to fail immediately if TTS provider is unavailable |
| `AUDIFY_SKIP_TTS_PREFLIGHT` | `0` | Set to `1` to skip TTS availability checks entirely |
| `SCRIPT_VALIDITY_MIN_WORDS` | `200` | Word count at which a generated script skips the QA graph's LLM validity judge; raise it to judge more scripts, lower it to spend less |

`SCRIPT_VALIDITY_MIN_WORDS` buys or saves LLM calls and decides nothing else.
The creator warns separately about a chapter whose own text is too thin to be
worth a generated script, on a threshold of its own, so tuning the judge does
not change which chapters are warned about.

The preflight runs before any chapter is sent to the LLM. (With library
publishing, missing book metadata is inferred with one LLM request when the
run is set up, which happens first.) For every provider it checks that the
service answers. For the `kokoro` provider (any Kokoro-compatible speech API) it
then synthesizes one short sentence with the configured `TTS_MODEL` and voice,
because a server can answer while lacking that model or voice: Ollama lists its
models whatever you ask for, and only the speech request says `model "kokoro"
not found` or `voice "Clarice" not found`. Audiobooks stop on a failed
preflight; other tasks log a warning and continue unless
`AUDIFY_STRICT_TTS_PREFLIGHT=1`.

## Logging Environment Variables

These variables supply defaults for callers that do not state their own, and
are read (from the environment or the `.keys` file, like every other setting)
when an entry point, the CLI or the REST API, configures logging:

| Variable | Default | Description |
|----------|---------|-------------|
| `AUDIFY_VERBOSE` | unset | Set to `1`, `true` or `yes` to also write log records to the console, as `--verbose` does |
| `AUDIFY_LOG_LEVEL` | `INFO` | Level name (`DEBUG`, `INFO`, `WARNING`, `ERROR`) or number for the `audify` loggers; an unknown value is rejected at startup |
| `AUDIFY_THIRD_PARTY_LOG_LEVEL` | `WARNING` | The same, for the libraries audify calls (httpx, litellm, urllib3 and the rest); raise it to see what was sent to a provider |
| `AUDIFY_API_LOG_FILE` | `audify.log` | Path the REST API writes its log file to; the compose service sets it to `/app/logs/audify.log`, mounted on the `api_logs` volume |

The two levels are separate because the two questions are:
`AUDIFY_LOG_LEVEL=DEBUG` asks what audify decided, not what every HTTP request
header was. A run wanting both sets `AUDIFY_THIRD_PARTY_LOG_LEVEL=DEBUG` too.

### Where the log file is

A command line run starts logging into a temporary directory, because it does
not yet know the name of its work folder: the creator takes that from the title
of the book. Once the work folder exists the log is moved into it
(`<work folder>/audify.log`) and the rest of the run is logged there, next to
`scripts/` and the M4B. A re-run of the same book appends to the log already in
the folder.

A run that ends before it has a work folder (a rejected option, a listing, a
failure while the creator is built) leaves its log in the temporary directory
and prints the path on stderr, as `Log file: /tmp/audify-log-.../audify.log`.

The REST API has no work folder, so it keeps a file of its own at
`AUDIFY_API_LOG_FILE`. Every log file rotates at 10 MB and keeps 3 older files.
Importing audify from another application configures nothing, so that
application keeps its own handlers and levels.
