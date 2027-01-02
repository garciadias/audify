# Audify

[![codecov](https://codecov.io/github/garciadias/audify/branch/main/graph/badge.svg)](https://codecov.io/github/garciadias/audify)
[![Tests](https://github.com/garciadias/audify/workflows/Run%20Tests/badge.svg)](https://github.com/garciadias/audify/actions)

Convert ebooks and PDFs to audiobooks using AI text-to-speech and translation services.

Audify is a pipeline and REST API that transforms written content into high-quality audio using:

- **Multiple TTS providers**: Kokoro or Qwen3-TTS (local), OpenAI, AWS Polly, or Google Cloud TTS
- **Ollama or a commercial LLM through LiteLLM** for translation
- **LLM-written scripts** that turn a book into an audiobook, podcast, lecture and more

## 🚀 Features

- **📚 Multiple Formats**: Convert EPUB ebooks and PDF documents, and folders of EPUB, PDF, TXT and MD files
- **📁 Directory Processing**: Create audiobooks from multiple files in a directory
- **🎙️ Audiobook Creation**: Generate audiobook-style content from books using LLM
- **🔄 Two-Stage Workflow**: Split processing and synthesis with `--process-only` / `--synthesize-only` for review, editing, and resumability
- **🎛️ Flexible Task System**: Transform content into audiobooks, podcasts, summaries, meditations, or custom styles
- **🌐 REST API**: HTTP API for programmatic synthesis and audiobook creation
- **🔒 Multiple TTS Providers**: Choose from Kokoro or Qwen3-TTS (local), OpenAI, AWS Polly, or Google Cloud TTS
- **🌍 Multi-language Support**: Narrate 17 languages and translate between them
- **🎵 High-Quality TTS**: Natural-sounding speech with multiple provider options
- **📚 Library Publishing**: Deliver finished books to an Audiobookshelf library with tags, cover and metadata
- **⚙️ Flexible Configuration**: Environment-based settings and `.keys` file support

## 📋 Prerequisites

### Core Requirements

- **Python 3.11-3.13**
- **UV package manager** ([installation guide](https://docs.astral.sh/uv/getting-started/installation/))

### For Local TTS Providers (Optional)

#### Kokoro TTS

- **Docker & Docker Compose** (for API services)
- **CUDA-capable GPU** (recommended for optimal performance)

### For OCR / PDF Escalation (Optional)

- **Tesseract OCR**: system binary for text extraction from scanned PDFs:
  - Linux: `sudo apt install tesseract-ocr`
  - macOS: `brew install tesseract`
  - Windows: [GitHub releases](https://github.com/UB-Mannheim/tesseract/wiki)

### For Cloud TTS Providers (Optional)

- **OpenAI TTS**: OpenAI API key ([get one here](https://platform.openai.com/api-keys))
- **AWS Polly**: AWS account with access keys ([AWS setup](https://aws.amazon.com/polly/))
- **Google Cloud TTS**: Google Cloud project with credentials ([GCP setup](https://cloud.google.com/text-to-speech))

## 📦 Installation as a command-line tool

You can install Audify as a standalone command-line tool using pip or uv:

```bash
pip install audify-cli
```

Or using uv (recommended):

```bash
uv pip install audify-cli
```

This installs the `audify` command. Give it a book and options:

- `audify book.epub`: LLM-written audiobook script, then narration (the default `--task audiobook`)
- `audify book.epub -T direct`: narrate the book's own text, no LLM script

and these subcommands:

- `audify publish --adopt`: publish outputs of older runs into an audiobook library
- `audify compare`: compare an audiobook against its source ebook
- `audify list-tasks` and `audify validate-prompt`: the task system below

Run `audify --help` to see every option.

## 🐳 Quick Start with Docker (For Kokoro TTS)

> **Note**: Docker is only required for the local services (Kokoro, Qwen3-TTS, Ollama, STT). You can skip to "Quick Start with Cloud TTS" if you prefer using OpenAI, AWS Polly, or Google Cloud TTS.

### 1. Clone and Setup

```bash
git clone https://github.com/garciadias/audify.git
cd audify
```

### 2. Start API Services

```bash
# Start Kokoro TTS, Ollama, and (optionally) the STT service
docker compose --profile kokoro --profile ollama --profile stt up -d

# Wait for services to be ready (~2-3 minutes; the STT service can take
# longer on first start while it downloads the faster-whisper model)
# Check status: docker compose ps

# Optionally start the REST API service as well
docker compose --profile kokoro --profile ollama --profile stt --profile api up -d
```

### 3. Install Python Dependencies

```bash
# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv sync
```

### 4. Setup Ollama Models

```bash
# The default script model (OLLAMA_MODEL) and translation model (OLLAMA_TRANSLATION_MODEL)
docker compose exec ollama ollama pull magistral:24b
docker compose exec ollama ollama pull qwen3:30b

# Or a lighter model for testing, passed with -m llama3.2:3b:
# docker compose exec ollama ollama pull llama3.2:3b
```

### 5. Convert Your First Book

```bash
# Narrate an EPUB as written (Kokoro TTS)
audify path/to/your/book.epub -T direct

# Narrate a PDF as written
audify path/to/your/document.pdf -T direct

# Have the LLM write an audiobook script from the EPUB, then narrate it
audify path/to/your/book.epub
```

In a checkout, `task run <file>` and `task audiobook <file>` are shortcuts for
the first and last of these.

## 🚀 Quick Start with Cloud TTS

If you prefer to use cloud TTS providers without Docker:

### 1. Clone and Install

```bash
git clone https://github.com/garciadias/audify.git
cd audify
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv sync
```

### 2. Configure Your TTS Provider

Create a `.keys` file with your credentials:

```bash
cp .keys.example .keys
# Edit .keys and add your provider credentials
# See Configuration section for details
```

### 3. Convert Books with Cloud TTS

```bash
# Using OpenAI TTS
audify book.epub -T direct --tts-provider openai

# Using AWS Polly
audify book.epub -T direct --tts-provider aws

# Using Google Cloud TTS
audify book.epub -T direct --tts-provider google
```

## 📖 Usage Examples

### Basic Audiobook Conversion

```bash
# English EPUB, narrated as written
audify book.epub -T direct

# PDF written in Portuguese
audify document.pdf -T direct --language pt

# With translation (English to Spanish)
audify book.epub -T direct --language en --translate es
```

### Audiobook Generation

```bash
# Create audiobook from EPUB
audify book.epub

# Limit to first 5 chapters
audify book.epub --max-chapters 5

# Only chapters 7 to 20, numbered as in the table of contents audify prints
audify book.epub --chapters 7-20

# Custom voice and language
audify book.epub --voice af_bella --language en

# With translation
audify book.epub --translate pt
```

### Translating a book

`--language` (`-l`) is the language the book is written in and `--translate`
(`-t`) the language to narrate it in. A Chinese book narrated in English:

```bash
audify book.epub -T direct -l zh -t en -v Zoey -vm phonon:40m-en \
    -m api:deepseek/deepseek-chat
```

Those two values are the only ones that decide whether a run is translated.
The language written inside the ebook is a hint, used when `-l` is left out:
a file that declares English while its text is Chinese narrates, titles and
publishes exactly as the command says. Asking to translate into the language
the run already reads (`-l en -t en`) is no translation at all: no model is
called, the item is the book itself and keeps its own folder.

Migration: a book whose ebook declares one language while `-l` says another
used to be published as if it were not translated. Re-running such a book now
publishes a translated item instead (its own `Title [lang]` folder), so the
item made by the earlier run stays behind and can be deleted by hand.

The text, the book's title, subtitle and description, and every chapter title
are translated with the `-m` model, so the player shows the chapters in the
language it speaks. The author names are kept, and the description ends with
the book's original title. Each title is translated once and kept in
`translations.<lang>.json` in the book's work folder, so re-runs use it
without calling the model. Titles are listed under `texts`, keyed by the text
they translate; the description is listed under `fields` by its field name,
with the text it was translated from, so a paragraph never becomes a key:

```json
{
  "version": 2,
  "texts": { "第一章": "Chapter One" },
  "fields": {
    "description": { "source": "简介", "text": "A blurb in English" }
  }
}
```

A file written by an earlier version keeps working: its description entry is
moved under `fields` the first time the book is run again, and nothing is
translated twice. Correct a translation by editing that file between
runs, not during one: the next run shows it in the chapter markers, in
`metadata.json` and in the item folder name. The title spoken at the start of
an episode is already part of that episode's audio, so delete the matching
`episodes/episode_NNN.mp3` and run again to have it announced anew. A
`metadata.override.json` value wins over any translation.

### Task System (Audiobook Styles)

Choose different transformation styles using the `--task` option or provide custom prompts:

```bash
# Podcast-style narration
audify book.epub --task podcast

# Concise summary
audify book.epub --task summary

# Guided meditation
audify book.epub --task meditation

# Classroom lecture
audify book.epub --task lecture

# Custom prompt file
audify book.epub --prompt-file my-prompt.txt

# List available tasks
audify list-tasks

# Validate a custom prompt file
audify validate-prompt my-prompt.txt
```

See [Tasks Guide](docs/tasks.md) for details on creating custom prompts.

### Using Commercial APIs (DeepSeek, Claude, GPT, Gemini)

Instead of local Ollama models, you can use commercial APIs for better quality or faster processing:

```bash
# Using DeepSeek
audify book.epub -m "api:deepseek/deepseek-chat"

# Any other LiteLLM provider: api:<provider>/<model>
audify book.epub -m "api:anthropic/<model>"
audify book.epub -m "api:openai/<model>"
audify book.epub -m "api:gemini/<model>"
```

The text after `api:` is a [LiteLLM model name](https://docs.litellm.ai/docs/providers);
use a model your provider currently serves.

**Setup Required**: Create a `.keys` file with your API keys for the provider(s) you intend to use. See [Commercial APIs Guide](docs/commercial-apis.md) for detailed instructions.

```bash
# Copy example file and add your keys
cp .keys.example .keys
# Edit .keys and add keys for your chosen provider(s):
# DEEPSEEK=your-deepseek-api-key-here
# ANTHROPIC=your-anthropic-api-key-here
# OPENAI=your-openai-api-key-here
# GEMINI=your-google-api-key-here
```

### Directory Input (Multi-file Processing)

Process multiple files from a directory into a single audiobook:

```bash
# Create audiobook from directory of files
audify path/to/directory/

# Process directory with translation
audify path/to/articles/ --translate es

# Directory with custom voice
audify path/to/papers/ --voice af_bella --language en
```

**Supported file types in directory**: EPUB, PDF, TXT, MD. TXT and MD files
are read only as part of a directory; a single one is refused.

The directory mode will:

- Process each file as a separate episode
- Use the filename as the episode title
- Combine all episodes into a single M4B audiobook with chapter markers
- Synthesize the title audio for each episode
- Name the output after the folder (title and artist tags, and a track number
  on each Part), so a player shows one album and plays it in order

A folder of mixed files is not one book, so it has no library identity: a
directory run publishes nothing, and neither do the per-file runs inside it,
whatever `--library-root` or `AUDIFY_LIBRARY_ROOT` says. The finished M4B stays
in the work folder, where `publish --adopt` can take it later.

**Options a directory input does not take**: `--graph`, `--fidelity-check`,
`--max-chapters`, `--chapters`, `--library-root` and `--replace-item` each
belong to a single book. A folder is narrated as one episode per file, so it
has no chapters to select or count; the graph pipeline and its fidelity check
narrate one book; and the folder has no Library item to publish or replace.
Given with a directory, any of them is refused with one message naming each
offending option, instead of being accepted and then ignored. Every other
option applies to a directory as it does to a single file (`--language`,
`--translate`, `--voice`, `--voice-model`, `--tts-provider`, `--task`,
`--prompt-file`, `--output`, `--save-text`, `--confirm`, `--warn-stop`,
`--process-only`, `--synthesize-only`, `--enrich`/`--no-enrich`, `--verbose`).
A Library root configured in the environment is a setting of the machine rather
than an option of the run, so `AUDIFY_LIBRARY_ROOT` never refuses a directory
run; it simply publishes nothing, as above.

### Two-Stage Workflow

Split audiobook creation into script generation and audio synthesis for review, editing, or resumability:

```bash
# Stage 1: Generate scripts only (no TTS)
audify book.epub --process-only

# Review/edit scripts in data/output/<book>/scripts/

# Stage 2: Synthesise audio from saved scripts
audify book.epub --synthesize-only
```

If a run is interrupted, re-running the same command will automatically skip episodes whose MP3 files already exist.

### Agentic QA Pipeline (experimental)

The `--graph` flag runs the LangGraph-based agentic pipeline instead of the legacy
orchestrator. It adds quality-assurance cycles on top of the same
`read → script_gen → synthesize → assemble → report` stages (see `docs/graph.md`).

```bash
# Run the graph pipeline with the boundary-sampling fidelity check enabled
audify book.epub --graph --fidelity-check
```

`--fidelity-check` enables the cycle-3 detector: after each episode is synthesized
it transcribes the head and tail of the audio via the STT service, then splits
again and re-synthesizes any chapter that looks truncated (up to 3 attempts), recording the
outcome in `quality_report.json`. It requires the docker-compose STT service
(`faster-whisper` on port 8888) and self-disables if no service is reachable.

### Advanced Options

```bash
# List available languages, TTS models, voices and providers
audify --list-languages
audify --list-models
audify --list-voices
audify --list-tts-providers

# Save extracted text
audify book.epub --save-text

# Skip confirmation prompts
audify book.epub -y

# Choose the work folder (in a checkout the default is data/output)
audify book.epub --output ~/audify-work

# Show detailed log messages in the terminal
audify book.epub --verbose
```

[docs/cli-reference.md](docs/cli-reference.md) lists every option.

## ⚙️ Configuration

### TTS Provider Configuration

Audify supports multiple TTS providers. Configure your preferred provider using environment variables or a `.keys` file:

#### Option 1: Using `.keys` File (Recommended)

Create a `.keys` file in the project root:

```bash
cp .keys.example .keys
```

Set `AUDIFY_KEYS_FILE` to read a file somewhere else instead (the default is
the `.keys` next to the package):

```bash
export AUDIFY_KEYS_FILE=/etc/audify/production.keys
```

Edit `.keys` and add your credentials:

```bash
# OpenAI TTS
OPENAI_API_KEY=sk-your-openai-api-key
OPENAI_TTS_MODEL=gpt-4o-mini-tts-2025-03-20
OPENAI_TTS_VOICE=coral

# AWS Polly
AWS_ACCESS_KEY_ID=your-aws-access-key
AWS_SECRET_ACCESS_KEY=your-aws-secret-key
AWS_REGION=us-east-1
AWS_POLLY_VOICE=Joanna
AWS_POLLY_ENGINE=neural

# Google Cloud TTS
GOOGLE_APPLICATION_CREDENTIALS=/path/to/credentials.json
GOOGLE_TTS_VOICE=en-US-Neural2-F
GOOGLE_TTS_LANGUAGE_CODE=en-US

# Default TTS Provider
TTS_PROVIDER=kokoro  # Options: kokoro, openai, aws, google, qwen
```

#### Option 2: Environment Variables

```bash
# Kokoro TTS API (Local)
export TTS_API_URL="http://localhost:8887/v1"
export TTS_MODEL="kokoro"  # model name sent with each request

# Phonon TTS through Ollama, on the same Kokoro provider
# (ollama pull phonon:40m-en; English voices such as Zoey)
# export TTS_API_URL="http://localhost:11434/v1"
# export TTS_MODEL="phonon:40m-en"   # or pass --voice-model phonon:40m-en --voice Zoey

# OpenAI TTS
export OPENAI_API_KEY="sk-your-key"
export OPENAI_TTS_MODEL="gpt-4o-mini-tts-2025-03-20"  # the default
export OPENAI_TTS_VOICE="coral"                        # the default

# AWS Polly
export AWS_ACCESS_KEY_ID="your-key"
export AWS_SECRET_ACCESS_KEY="your-secret"
export AWS_REGION="us-east-1"
export AWS_POLLY_VOICE="Joanna"     # Neural voices recommended
export AWS_POLLY_ENGINE="neural"    # "standard" or "neural"

# Google Cloud TTS
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/credentials.json"
export GOOGLE_TTS_VOICE="en-US-Neural2-F"
export GOOGLE_TTS_LANGUAGE_CODE="en-US"

# Qwen3-TTS (Local, docker compose profile "qwen")
export QWEN_API_URL="http://localhost:8890"

# Default Provider
export TTS_PROVIDER="kokoro"  # Options: kokoro, openai, aws, google, qwen

# Ollama Configuration
export OLLAMA_API_URL="http://localhost:11434"
export OLLAMA_TRANSLATION_MODEL="qwen3:30b"
export OLLAMA_MODEL="magistral:24b"
```

### Choosing a TTS Provider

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

### Docker Services

The `docker-compose.yml` configures local services using Docker Compose profiles:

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
# Start specific services by profile
docker compose --profile kokoro --profile ollama --profile stt up -d

# Start all local services including the API
docker compose --profile kokoro --profile ollama --profile stt --profile api up -d

# Add Qwen3-TTS to any of these with --profile qwen
docker compose --profile qwen up -d

# Read the API's log (it writes to the api_logs volume)
docker compose exec api tail -f /app/logs/audify.log
```

The STT service is consumed by the agentic QA pipeline's
boundary-sampling fidelity check (see `CONTEXT.md`). It exposes
`POST /transcribe` (multipart audio + optional `start_s`/`end_s`/`language`
form fields) and `GET /health`. Setting `STT_MOCK=true` on the container
short-circuits the model load and returns canned transcripts, which is
useful when running the stack on a machine without a GPU.

Commercial TTS providers (OpenAI, AWS, Google) and LLM APIs (DeepSeek, Claude, GPT, Gemini) work without Docker.

## 📁 Output Structure

Every run, whatever its `--task`, keeps its files in one work folder per book:

```text
data/output/
└── [book_name]/
    ├── episodes/
    │   ├── episode_001.mp3         # One episode per chapter
    │   ├── episode_002.mp3
    │   └── ...
    ├── scripts/                    # Generated scripts
    │   ├── episode_001_script.txt
    │   ├── original_text_001.txt
    │   ├── chapter_titles.json
    │   └── ...
    ├── chapters.txt                # FFmpeg chapter metadata
    ├── audify.log                  # The run's log, moved in here
    ├── metadata.override.json      # Your corrections, if any (see below)
    ├── translations.<lang>.json    # Translated titles, for a --translate run
    └── [book_name].m4b             # Final M4B audiobook (or Parts)
```

Every M4B and every Part is encoded at 64 kbps. A book longer than 14 hours
of audio is cut at chapter boundaries into Parts (`[book_name]_part1.m4b`,
`[book_name]_part2.m4b`, ...); a Library item names them `... - Part 01.m4b`.

A run logs into a temporary directory until its work folder exists, then moves
`audify.log` in there and keeps logging to it, so no run leaves a log file in
the directory it was started from. A run that ends before it has a work folder
prints the path of the log it left behind. The REST API keeps a log file of its
own (`AUDIFY_API_LOG_FILE`). See
[docs/configuration.md](docs/configuration.md#where-the-log-file-is).

A book's work folder is named after the book's own title, cleaned for the
filesystem, whichever command made it; a book whose ebook declares no title
is named after its file, and a directory run is named after the directory.
The former `audify convert` command named the folder after the ebook's file name, so a
book narrated both ways had two work folders and a `metadata.override.json`
that applied to one of them. A `convert` book in progress whose file name
differs from its title (a download names the file its own way) is therefore
re-created under the title's name on the next run, so rename the old folder
(or move its episodes) first if you want it to resume.
Work folders and M4B names keep non-Latin letters, so a book titled `三体`
or `Война и мир` works in `三体/` and `война_и_мир/` respectively.
Vowel signs and vocalisation marks stay attached to their letter, so
Devanagari, Thai, vocalised Arabic and pointed Hebrew titles keep their
own folders too.
Names longer than 120 UTF-8 bytes are shortened and end in a hash of the
name they were made from. A name with no usable title in it, such as
punctuation alone or just a recognized download-site label, gets a stable
`book_<hash>` name.
A book already in progress under a work folder whose name is longer than
120 bytes (long download-style stems reach that easily) is re-created
under the shortened name on the next run, and the old folder stays behind
with its finished episodes; rename it (or move its episodes) before that
run if you want the book to resume rather than start over.
The same applies to a name that mixes non-Latin and Latin words, such as
`三体 Evo`: earlier versions dropped the non-Latin letters and wrote to
`evo/`, and the book now uses `三体_evo/`, so rename the old folder (or move
its episodes) before the next run.
A separator between two words, such as the dash in `Guerra e Paz - Liev
Tolstoi`, used to leave two underscores in the name
(`guerra_e_paz__liev_tolstoi/`) and now leaves one
(`guerra_e_paz_liev_tolstoi/`), because the separator is removed before the
underscores are collapsed. A name made that way is now the name its own
stem cleans to, which is what lets `publish --adopt` pair a loose M4B with
its ebook. Any book in progress in a folder with two underscores in a row
is re-created under the single-underscore name, so rename the old folder
(or move its episodes) before the next run.
If an older run wrote episodes directly under the output root or into a
shared folder, check which book they belong to before moving them.

**Directory audiobook output:**

```text
data/output/
└── [directory_name]/
    ├── episodes/
    │   ├── episode_001.mp3     # Episode from first file
    │   ├── episode_002.mp3     # Episode from second file
    │   └── ...
    ├── scripts/
    │   ├── episode_001_script.txt
    │   └── ...
    ├── chapters.txt            # Chapter metadata
    ├── audify.log              # The run's log, moved in here
    └── [directory_name].m4b    # Combined audiobook
```

## 📚 Publishing to an audiobook library (Audiobookshelf)

`data/output` is Audify's **work directory**: scripts, episodes and temporary
files live there. To deliver finished books to an audiobook server, point
`--library-root` (or the `AUDIFY_LIBRARY_ROOT` environment variable) at the
folder the server scans. It must be a different folder from `--output`.

```bash
audify book.epub --library-root ~/Audiobooks
```

`AUDIFY_LIBRARY_ROOT` is the command line's default only. The REST API does not
read it: an upload publishes only into the `library_root` its request names
(see [the REST API page](docs/rest-api.md)), so a deployment that relied on the
server's variable must now send the field with each request.

At the end of a successful run, Audify publishes one **Library item** per book:

```text
~/Audiobooks/
└── Clara E. Mattei/                     # first author ("Unknown Author" if none)
    └── [Series/]A Ordem do Capital/     # series folder only when known
        ├── A Ordem do Capital.m4b       # or "... - Part 01.m4b", "... - Part 02.m4b"
        ├── A Ordem do Capital.epub      # the source ebook, so the server shows both
        ├── cover.jpg
        ├── metadata.json                # Audiobookshelf metadata (wins over tags)
        └── .audify.json                 # item manifest (identity, file hashes)
```

The M4B carries the same metadata as standard MP4 tags, so other players show
it too. Re-running the same book updates the same folder, so listening progress
is kept, even when the title or author changed. Files you replaced by hand (for
example `cover.jpg`) are kept. Other tasks publish separate items:
`Title (Podcast)` for derived works, and `Title [pt]` for `--translate pt`.

A translated item is the one exception to the folder staying put: when its
translated title changes between runs (the first run could not reach the
model, or you corrected the wording in `translations.<lang>.json`), the
folder is renamed with the audio and the metadata, so all three agree. The
rename is listed in the plan a dry run prints. The server treats the new
path as a new book, so progress on it starts over and any link or playlist
pointing at the old folder breaks; if a folder of the new name is already
there, the rename is skipped with a warning and the item keeps its own.

Items published by an older version with `--translate` set to the book's own
language (`-l en -t en`) recorded that language in `.audify.json`, where a run
records none today, and the fallback that still recognised them is gone. Such
an item is no longer matched: the next run either refuses, because the book's
folder is in the way, or publishes a second item next to it. Two ways to avoid
that, both before you re-run the book: re-publish each affected book with the
previous version, which rewrote the identity in place, or open the item's
`.audify.json` and set `"language": null` inside `"identity"`. A duplicate
that already happened is fixed by deleting the newer folder and correcting
the older item's manifest the same way.

The item records which chapters it was made from (`--chapters`,
`--max-chapters`). A re-run with the same chapters updates it; a run of other
chapters (say `--chapters 3-5` over the whole book) is not published, so it
never replaces the full audiobook. The run's M4B stays in its work folder and
the work folder's `audify.log` names both selections. Pass `--replace-item` to
replace the item anyway, on a conversion or on `publish --adopt`. An item
published before selections were recorded
cannot be checked,
so its next publish updates it, with a warning; re-run each such book once with
its original `--chapters` to record them. Items made by `publish --adopt` are
the exception: their old work folder's name tells which chapters they hold.

A book is recognised across runs by a hash of its text, so a book Audify
cannot read the text of (a damaged EPUB, a PDF that yields nothing) has no
such key. That book is published the first time and never updated after: the
run warns, naming the book and why the key could not be computed, and says
that nothing was published when its folder is already there. Repair or
re-export the file, then run it again.

A book whose Episodes have a gap (Episode 2 failed, say) is still assembled
and published, so the audio you waited for is not lost. The run warns, and
`.audify.json` records the Episode numbers it has no audio for
(`"missing_episodes": [2]`), which marks the item incomplete until a run of
the whole book replaces it. To see that for a book already in the library,
point `compare` at it:

```bash
audify compare ~/Documents/Books/book.epub \
    ~/Audiobooks/"Clara E. Mattei"/"A Ordem do Capital"/"A Ordem do Capital.m4b"
```

### Correcting a book's metadata

Do not fix a book in the Audiobookshelf web UI: the next re-run rewrites
`metadata.json` and overwrites that edit. Put corrections in
`metadata.override.json` inside the book's folder in the work directory
(next to `scripts/`, named after the book's title), then re-run. Override
values win over the ebook and every lookup, and `null` clears a wrong value:

```json
{
  "title": "A Ordem do Capital",
  "authors": ["Clara E. Mattei"],
  "series": ["Ensaios #2"],
  "published_date": "2023",
  "publisher": null
}
```

Empty fields are then filled from public catalogues (Open Library, then Google
Books when `GOOGLE_BOOKS_API_KEY` is set), matched by ISBN or by title and
author. Existing values are never replaced, a missing cover is fetched from Open
Library by ISBN, and `.audify.json` records where each field came from. Fields
still empty that can be read off the text (description, genres, tags,
subtitle) are then inferred by the run's LLM from the opening of the book;
facts such as ISBN, date, publisher, series and authors are never guessed.
Small local models can get details of a blurb wrong, so review fields marked
`llm` in `.audify.json` and correct them in the override. Set
`AUDIFY_METADATA_LOOKUP=0` to turn both lookups off.

Both rungs run when the run publishes and are skipped when it does not, because
a run that keeps its audio in the work folder has nothing to fill. Say so
explicitly with `--enrich` or `--no-enrich`: `--enrich` fills `metadata.json`
in the work folder (useful before a later `publish --adopt`) without a library
root, and `--no-enrich` publishes a book with only what the ebook and the
override say. `AUDIFY_METADATA_LOOKUP=0` still turns both lookups off for every
run on the machine, whatever the flag says.

A title cleared with `null` stays cleared: it is not refilled from the file
name, and the library item's title field stays empty. Such an item is named
after the source ebook's file instead (`the_wandering_earth/`,
`the_wandering_earth.m4b`), with the rendition's own suffix kept
(`the_wandering_earth [pt]`), and `Untitled` only when the run has no ebook
at all. The work folder is unaffected: it is still named after the title the
ebook itself declares, so clearing a title does not start a new run.

Accepted fields: `title`, `subtitle`, `authors`, `narrators`, `series`,
`genres`, `tags`, `published_date`, `publisher`, `description`, `isbn`,
`language`.

### Adopting books made before Library items existed

Older runs left the M4B inside the work directory without book tags. Turn them
into Library items without new TTS:

```bash
# Dry run: prints, per book, the matched ebook, target folder and files.
audify publish --adopt --output data/output --library-root ~/Audiobooks \
    --ebooks ~/Documents/Books --narrator "Kokoro (af_bella)"

# Same plan, carried out.
audify publish --adopt --apply --output data/output --library-root ~/Audiobooks \
    --ebooks ~/Documents/Books --narrator "Kokoro (af_bella)"
```

Each old output is paired with the ebook whose cleaned file name matches the
output's folder name (`_part1`, `_part2`, ... become Parts of one book).
Folders named after a title that differs from the ebook's file name, which
is what a run writes today, are reported without an ebook: rename such a
folder to the ebook's cleaned file name before applying if you want them
paired. A `--chapters` run (`<book>_chapters_<selection>/`) is paired with
its book's ebook too, and the same rule as `--replace-item` on a conversion
decides whether it may replace an existing item: by default a run of other
chapters than the item holds is reported as `SKIP`, and `--replace-item`
publishes it anyway. Use that flag deliberately: the adopted output replaces
the item's audio and its own old M4B is then removed, so a selection adopted
over a full book leaves the full audiobook nowhere. When a full
run and a selection of one book sit side by side, only the first is adopted;
the other is reported as `SKIP` and keeps its M4B. The item records the
selection read from the folder name. That is a best guess: `--max-chapters`
is not part of a folder name, so such a run is recorded as the whole book. A
`metadata.override.json` in the old folder is applied first, so wrong titles
can be fixed before applying. `--narrator` is taken as given, because a book
made by an older Audify may name a voice no current setting can produce; a
label that does not read as `Engine (voice)` is reported and adopted anyway.
Empty fields are filled from the public catalogues, as they are for a new
run. The LLM rung is off, so adopting a whole folder needs no model running;
add `--infer` (with `--llm-model` and `--llm-base-url`, the same options and
defaults as a conversion) to fill an empty description, genres, tags and
subtitle from each book's own text.
Once the Library item exists, only the old M4B
and `cover.jpg` are removed; the folder keeps its scripts and episodes.
Outputs with no ebook are published without one and reported. Running it
again does nothing.

## 🛠️ Development

### Available Tasks

```bash
task test              # ruff --fix, mypy, then pytest with coverage
task integration-test  # Socket-bound and Docker-backed tests
task format            # ruff check --fix
task run book.epub     # audify book.epub --task direct
task audiobook book.epub  # audify book.epub --task audiobook
task up                # Start Kokoro, Ollama and STT with Docker
task api               # Start REST API server (dev mode, port 8000)
task docs              # Build the documentation
```

### Local Development Setup

```bash
# Install development dependencies
uv sync --group dev

# Run tests
task test

# Format code
task format

# Type checking (task test runs it first)
mypy ./audify ./tests --ignore-missing-imports
```

## 🌐 REST API

Audify exposes a FastAPI HTTP server for programmatic access to synthesis and audiobook creation.

### Starting the API

```bash
# Development mode (auto-reload)
task api

# Or via Docker, with Kokoro and Ollama
docker compose --profile kokoro --profile ollama --profile api up -d
```

The API runs on `http://localhost:8000` by default.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/metrics` | Prometheus metrics (request counts, latencies) |
| `GET` | `/providers` | List available TTS providers |
| `GET` | `/voices?provider=kokoro&language=en` | List voices for a provider |
| `POST` | `/synthesize` | Narrate an EPUB to M4B or a PDF to MP3, without an LLM |
| `POST` | `/audiobook` | Convert EPUB or PDF to M4B audiobook |

### Example: Synthesize an EPUB

```bash
curl -X POST http://localhost:8000/synthesize \
  -F "file=@book.epub" \
  -F "voice=af_bella" \
  -F "language=en" \
  --output book.m4b
```

### Example: Create an M4B Audiobook

```bash
curl -X POST http://localhost:8000/audiobook \
  -F "file=@book.epub" \
  -F "voice=af_bella" \
  -F "language=en" \
  -F "llm_model=qwen3.5:4b" \
  -F "graph=true" \
  --output book.m4b
```

`graph=true` runs the LangGraph pipeline, the same as the CLI's `--graph`
flag (experimental, off by default).

### API Reference

Interactive docs are available at `http://localhost:8000/docs` (Swagger UI) once the server is running.

### Container image

Every push to `main` publishes the API image to GHCR as
`ghcr.io/garciadias/audify-api:latest` and `ghcr.io/garciadias/audify-api:sha-<commit>`.
Pin the `sha-` tag in deployments that should not move on their own.

## 🏗️ Architecture

Audify uses a flexible multi-provider architecture supporting both local and cloud services:

```text
┌──────────────────────────────────┐
│   Audify REST API (port 8000)    │
│ • POST /synthesize               │
│ • POST /audiobook                │
│ • GET  /voices, /providers       │
└──────────────┬───────────────────┘
               │
┌──────────────▼───────────────────┐
│   Audify CLI / Python API        │
│ • EPUB/PDF Reader, inline TXT/MD │
│ • LLM Script Generation          │
│ • Audio Combine & M4B Assembly   │
└──────┬───────────────────────────┘
       │
       ├─── TTS Providers ───────────┐
       │    ├─ Kokoro (local)        │
       │    ├─ Qwen3-TTS (local)     │
       │    ├─ OpenAI TTS            │
       │    ├─ AWS Polly             │
       │    └─ Google Cloud TTS      │
       │                             │
       └─── LLM APIs ───────────────┘
            ├─ Ollama (local)
            ├─ DeepSeek
            ├─ Claude
            ├─ GPT
            └─ Gemini
```

### Key Components

- **Text Extraction**: EPUB/PDF parsing with chapter detection
- **Translation**: LiteLLM + Commercial/Local LLMs for high-quality translation
- **Task System**: Flexible prompt management for audiobook, podcast, summary, meditation, and lecture styles
- **TTS**: Multi-provider support (Kokoro, Qwen3-TTS, OpenAI, AWS Polly, Google Cloud TTS)
- **Audiobook Generation**: LLM-powered script creation with commercial API support
- **Audio Processing**: Pydub for format conversion and combining
- **API Management**: Unified API key management via `.keys` file or environment variables
- **Library Delivery**: Resolves book metadata and publishes Library items (`audify/library/`)

## 🌍 Supported Languages

**Primary**: English, Spanish, French, German, Italian, Portuguese, Polish, Turkish, Russian, Dutch, Czech, Arabic, Chinese, Hungarian, Korean, Japanese, Hindi

**Translation**: Any language pair supported by your Ollama model

## 🔧 Troubleshooting

### Common Issues

**Services not responding (Docker/Kokoro):**

```bash
# Check service status
docker compose ps

# Restart services
docker compose restart

# Check logs
docker compose logs kokoro
docker compose logs ollama
docker compose logs stt
```

**Commercial API errors:**

```bash
# Check which keys are set, without printing them
grep -o '^[A-Z_]*=' .keys

# Try the model on the first chapter of a book
uv run audify book.epub -m api:deepseek/deepseek-chat --max-chapters 1 -y --verbose
```

Errors are written to the run's `audify.log`, whose path the run prints when it
starts; `--verbose` shows them in the terminal as well.

**TTS Provider issues:**

```bash
# List available TTS providers and what each one needs
uv run audify --list-tts-providers

# Try a provider on the first chapter of a book
uv run audify book.epub -T direct --tts-provider openai --max-chapters 1 -y --verbose

# Check provider credentials in .keys file
# OpenAI: OPENAI_API_KEY
# AWS: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
# Google: GOOGLE_APPLICATION_CREDENTIALS (path to JSON file)
```

**Ollama model not found:**

```bash
# List available models
docker compose exec ollama ollama list

# Pull required model
docker compose exec ollama ollama pull qwen3:30b
```

**GPU issues:**

```bash
# Check GPU availability
docker compose exec kokoro nvidia-smi
docker compose exec stt nvidia-smi

# If no GPU, services will run on CPU (slower). For the STT service,
# set STT_MOCK=true to skip the model load entirely.
```

### Performance Tips

- Use SSD storage for model caching
- Ensure adequate GPU memory (8GB+ recommended) for Kokoro
- Use lighter models for testing: `llama3.2:3b` instead of `magistral:24b`
- Commercial TTS providers (OpenAI, AWS, Google) are faster than local Kokoro
- Commercial LLM APIs often provide better latency than local Ollama
- Consider running local services on separate machines for large workloads
- Use cloud providers for production workloads requiring high reliability

## 📚 Examples

`examples/commercial_api_demo.py` shows how `api:` model names map to LLM
clients and prints example commands. It sends no requests.

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](docs/contributing.md) for details.

### Development Workflow

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `task test`
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License; see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Kokoro TTS](https://github.com/hexgrad/kokoro) for high-quality speech synthesis
- [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) for serving Kokoro over FastAPI
- [Ollama](https://ollama.com/) for local LLM inference
- [LiteLLM](https://www.litellm.ai/) for unified LLM API interface
- [OpenAI](https://openai.com/) for GPT and TTS APIs
- [Anthropic](https://www.anthropic.com/) for Claude API
- [DeepSeek](https://www.deepseek.com/) for DeepSeek API
- [Google](https://cloud.google.com/text-to-speech) for Gemini and Cloud TTS
- [AWS Polly](https://aws.amazon.com/polly/) for Text-to-Speech service
