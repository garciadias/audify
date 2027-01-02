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
# TTS provider (kokoro, openai, aws, google, qwen)
TTS_PROVIDER=kokoro

# Speech API for the "kokoro" provider (Kokoro-FastAPI or any server with the
# same OpenAI-style /v1/audio/speech API). KOKORO_API_URL, the older name, is
# still read when TTS_API_URL is unset. An exported variable of either name
# beats either name in .keys.
TTS_API_URL=http://localhost:8887/v1
# Model name sent with each speech request (default: kokoro). Any server with
# the same OpenAI-style /v1/audio/speech API works, e.g. Ollama's Phonon:
#   TTS_API_URL=http://localhost:11434/v1
#   TTS_MODEL=phonon:40m-en    # then pick a Phonon voice: --voice Zoey
TTS_MODEL=kokoro

# Qwen3-TTS (compose profile "qwen")
QWEN_API_URL=http://localhost:8890
QWEN_TTS_VOICE=Vivian

# OpenAI TTS
OPENAI_API_KEY=sk-your-key
OPENAI_TTS_MODEL=gpt-4o-mini-tts-2025-03-20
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

## TTS Providers

| Provider | Select it with | Runs | Needs | Default voice |
|----------|----------------|------|-------|---------------|
| **Kokoro** | `--tts-provider kokoro` (the default) | Locally, compose profile `kokoro` (GPU) | `TTS_API_URL`, default `http://localhost:8887/v1` | `af_bella` (`--voice`) |
| **Phonon** | `--tts-provider kokoro --voice-model phonon:40m-en` (`phonon:40m-pt` for Portuguese) | Locally, inside the `ollama` service | `TTS_API_URL=http://localhost:11434/v1` and the model pulled into Ollama | None: pass `--voice`, such as `Zoey` (English) or `Débora` (Portuguese) |
| **Qwen3-TTS** | `--tts-provider qwen` | Locally, compose profile `qwen` (GPU) | `QWEN_API_URL`, default `http://localhost:8890` | `Vivian` (`QWEN_TTS_VOICE`), also for an English Kokoro voice |
| **OpenAI** | `--tts-provider openai` | Cloud | `OPENAI_API_KEY` | Nine English Kokoro voices map to OpenAI ones (`af_bella` becomes `nova`); with no voice, `OPENAI_TTS_VOICE` (`coral`). Model `gpt-4o-mini-tts-2025-03-20` (`OPENAI_TTS_MODEL`) |
| **AWS Polly** | `--tts-provider aws` | Cloud | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` | `Joanna`, neural engine (`AWS_POLLY_VOICE`, `AWS_POLLY_ENGINE`), also for an English Kokoro voice |
| **Google Cloud TTS** | `--tts-provider google` | Cloud | `GOOGLE_APPLICATION_CREDENTIALS` | One voice per language (`GOOGLE_TTS_VOICE_<LANG>`, such as `pt-BR-Neural2-C` for `GOOGLE_TTS_VOICE_PT`), also for an English Kokoro voice |

Phonon is not a provider of its own: it speaks the same speech API as Kokoro,
so the `kokoro` provider drives it once `TTS_API_URL` points at Ollama and
`--voice-model` names the Phonon model. The CLI's default `--voice` is the Kokoro voice
`af_bella`. The cloud and Qwen providers replace only English Kokoro voices
(names starting `af_`, `am_`, `bf_` or `bm_`), as the last column says; any
other voice is passed to the provider as given, so with those providers pass
a voice of their own, such as `--voice pt-BR-Neural2-C` for Google. `audify --list-tts-providers` shows which providers
are configured on this machine.

### Qwen3-TTS

| Variable | Default | Description |
|----------|---------|-------------|
| `QWEN_API_URL` | `http://localhost:8890` | Qwen3-TTS service the `qwen` provider calls |
| `QWEN_TTS_VOICE` | `Vivian` | Voice used when the run names none, or names an English Kokoro voice |
| `QWEN_HEALTH_TIMEOUT` | `8` | Seconds each health check may take |
| `QWEN_HEALTH_RETRIES` | `3` | Health checks before the provider counts as unavailable |

## Google Cloud TTS Configuration

A Google voice passed with `--voice` is used as given. Otherwise (no voice, or
an English Kokoro voice such as the default `af_bella`) each language has a
default,
which `GOOGLE_TTS_VOICE_<LANG>` overrides:

```ini
GOOGLE_TTS_VOICE_EN=en-US-Neural2-F   # the default for English
GOOGLE_TTS_VOICE_PT=pt-BR-Neural2-C   # the default for Portuguese
```

The variables exist for `AR`, `DE`, `EN`, `ES`, `FR`, `HI`, `IT`, `JA`, `KO`,
`NL`, `PL`, `PT`, `RU`, `TR` and `ZH`. For Czech and Hungarian, which have
none, `GOOGLE_TTS_VOICE` is used when its locale matches the language.

:::{warning}
**Important:** The voice locale must match the language. If you specify a voice like `en-US-Chirp-HD-F`, you should set `GOOGLE_TTS_LANGUAGE_CODE=en-US`. Mismatched values will cause errors.
:::

## Docker Services

The `docker-compose.yml` provides local services via profiles; every service
has one, so `docker compose up` without a `--profile` starts nothing:

| Service    | Profile  | Port  | Built from | GPU | What it does |
|------------|----------|-------|------------|-----|--------------|
| `ollama`   | `ollama` | 11434 | `ollama/ollama` | Yes | Script and translation LLMs; also serves Phonon speech |
| `kokoro`   | `kokoro` | 8887  | `ghcr.io/remsky/kokoro-fastapi-gpu` | Yes | Kokoro speech API (8880 inside the container) |
| `qwen-tts` | `qwen`   | 8890  | `Dockerfile.qwen-tts`, model `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | Yes | Qwen3-TTS speech API |
| `stt`      | `stt`    | 8888  | `Dockerfile.stt`, faster-whisper `large-v3` | Yes | Speech to text for the QA fidelity check |
| `api`      | `api`    | 8000  | `Dockerfile.api` | No | REST API; needs `kokoro` and `ollama`, and reaches `qwen-tts` when it runs |

Ollama keeps its models in `~/.ollama` on the host. The Qwen3-TTS and STT
models are downloaded on first start into the `qwen_hf_cache` and
`whisper_models` volumes, so those services take minutes to report healthy
the first time.

```bash
docker compose --profile kokoro --profile ollama up -d  # Start TTS + LLM
docker compose --profile kokoro --profile ollama --profile api up -d  # Include API
docker compose --profile qwen --profile stt up -d  # Qwen3-TTS and speech to text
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
| `AUDIFY_DEFAULT_LANGUAGE` | `en` | Language a run narrates in when neither the caller nor the file declares one |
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
| `CHAPTER_TITLE_PAUSE_MS` | `1000` | Silence after a spoken chapter title, in milliseconds |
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

## REST API Settings

The REST API accepts bodies from whoever can reach it, so what one request may
store is a property of the deployment:

| Variable | Default | Description |
|----------|---------|-------------|
| `AUDIFY_MAX_UPLOAD_BYTES` | `536870912` | Largest upload either `POST` endpoint stores (512 MiB) |

A file name that does not end in `.epub` or `.pdf` is refused with 400 before
any of the body is written, and a body above the limit with 413, the partial
file removed. The default is comfortably above the largest real EPUB or PDF
book and far below a container filesystem; a value that is not a positive
whole number is refused with a warning and the default is used.

`AUDIFY_DEFAULT_LANGUAGE` (above) is the last step of the language rule both
endpoints follow: the request's `language` field, then the language the file
declares (an EPUB's `dc:language`, a PDF's `/Lang`), then this default. See
[the REST API page](rest-api.md).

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

## Speech-to-Text Service

The `stt` service (`scripts/stt_api.py`) reads these. The compose file sets
the host, model, device, compute type and download root; the rest keep their
defaults:

| Variable | Default | Description |
|----------|---------|-------------|
| `STT_HOST` | `127.0.0.1` | Address the service listens on (compose: `0.0.0.0`) |
| `STT_PORT` | `8888` | Port the service listens on |
| `STT_MODEL` | `large-v3` | faster-whisper model |
| `STT_DEVICE` | `cuda:0` | Device the model runs on |
| `STT_COMPUTE_TYPE` | `float16` | faster-whisper compute type |
| `STT_DOWNLOAD_ROOT` | `/models` | Where the model is downloaded (the `whisper_models` volume) |
| `STT_MOCK` | `false` | `true` skips the model load and returns canned transcripts |
| `STT_MAX_UPLOAD_BYTES` | `209715200` | Largest upload accepted (200 MiB) |
| `STT_FFMPEG_TIMEOUT_S` | `120` | Seconds FFmpeg may take to cut and resample an upload |
