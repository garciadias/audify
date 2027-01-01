# CLI Reference

## Synopsis

```bash
audify [OPTIONS] [PATH]
audify list-tasks
audify validate-prompt PROMPT_FILE
```

## `audify [OPTIONS] [PATH]`

Main conversion command. When `PATH` is omitted, prints help. When `PATH` is a
directory, processes all supported files inside it.

### Arguments

| Argument | Description                                |
|----------|--------------------------------------------|
| `PATH`   | Path to an EPUB, PDF, or directory         |

### Conversion options

| Option           | Short  | Description                                                         | Default             |
|------------------|--------|---------------------------------------------------------------------|---------------------|
| `--task`         | `-T`   | Task name: `direct`, `audiobook`, `podcast`, `summary`, `meditation`, `lecture` | `audiobook` |
| `--prompt-file`  | `-pf`  | Path to a custom prompt file (overrides `--task`)                   |                     |
| `--tts-provider` | `-tp`  | TTS provider: `kokoro`, `openai`, `aws`, `google`, `qwen`           | `kokoro`            |
| `--voice`        | `-v`   | Voice name or ID for the selected TTS provider                      | `af_bella`          |
| `--voice-model`  | `-vm`  | Model name sent to the Kokoro-compatible speech API (`phonon` for Ollama's Phonon) | `TTS_MODEL` or `kokoro` |
| `--language`     | `-l`   | Language the book is written in (also the audio's, without `--translate`); wins over the language the file declares | `en`          |
| `--translate`    | `-t`   | Translate text to this language; for a single book the title and chapter titles too (not for a directory). The same language as `-l` is no translation |                     |
| `--llm-model`    | `-m`   | LLM model name. Prefix with `api:` for cloud (e.g. `api:openai/gpt-4o`) | `magistral:24b` |
| `--llm-base-url` |        | Base URL for local Ollama API                                       | `http://localhost:11434` |
| `--max-chapters` | `-mc`  | Maximum chapters to process (EPUB only)                             |                     |
| `--chapters`     | `-ch`  | Chapters to narrate, e.g. `7-20` or `3,5,9-11` (EPUB only; applied before `--max-chapters`) | all chapters |
| `--output`       | `-o`   | Output directory                                                    |                     |
| `--save-text`    | `-st`  | Save extracted or generated text to a file                          |                     |
| `--confirm`      | `-y`   | Skip confirmation prompts                                           |                     |
| `--warn-stop`    | `-ws`  | Prompt before continuing when a [verification check](verification.md) finds a short episode or a chapter mismatch | |
| `--process-only` |        | Only extract text and generate scripts (no TTS). Use `--synthesize-only` later to produce audio. |  |
| `--synthesize-only` |     | Skip extraction/script generation; synthesise audio from previously saved scripts (requires a prior `--process-only` run). | |
| `--verbose`      |        | Also show log records on the console (they always go to `audify.log` in the book's [work folder](configuration.md#where-the-log-file-is)) | |

### Library options

| Option            | Description                                                        | Default |
|-------------------|--------------------------------------------------------------------|---------|
| `--library-root`  | Folder the audiobook server scans; a finished book is published there as a Library item. Must be separate from `--output`. Env: `AUDIFY_LIBRARY_ROOT` | not published |
| `--replace-item`  | Replace the book's Library item even when it was made from other chapters | off |
| `--enrich` / `--no-enrich` | Fill empty book metadata from the public catalogues and the run's LLM. `AUDIFY_METADATA_LOOKUP=0` turns both lookups off for every run | on when the run publishes |

### Info / listing options

| Option                   | Short  | Description                                               | Default |
|--------------------------|--------|---------------------------------------------------------|---------|
| `--list-languages`       | `-ll`  | Print all supported language codes                        |         |
| `--list-models`          | `-lmm` | List TTS models available from Kokoro API                 |         |
| `--list-voices`          | `-lv`  | List voices available from the selected TTS provider      |         |
| `--list-tts-providers`   | `-ltp` | Show all TTS providers and their configuration status     |         |
| `--create-voice-samples` | `-cvs` | Generate an M4B sample file with all available voices     |         |
| `--max-samples`          | `-ms`  | Maximum number of voice samples to create                 | `5`     |
| `--version`              | `-V`   | Print version and exit                                    |         |
| `--help`                 |        | Show help and exit                                        |         |

A speech server that lists models but has no voice endpoint (Ollama's TTS, for
example) answers 404 there. `--create-voice-samples` still samples every model
it listed, once each, with the voice of the run (`--voice`).

### Examples

```bash
# Direct TTS (no LLM)
audify book.epub --task direct

# LLM-enhanced audiobook (default task)
audify book.epub

# Podcast-style audio using OpenAI TTS
audify book.epub --task podcast --tts-provider openai

# Use a cloud LLM with local Kokoro TTS
audify book.epub --llm-model api:openai/gpt-4o

# Use a custom prompt
audify book.epub --prompt-file my-prompt.txt

# Process all EPUBs in a directory
audify ./my-books/ --task audiobook --tts-provider kokoro

# Two-stage workflow: generate scripts first, synthesise later
audify book.epub --process-only
audify book.epub --synthesize-only

# List all voices for Kokoro
audify --list-voices --tts-provider kokoro

# Translate to Spanish
audify book.epub --translate es
```

## `audify list-tasks`

Print all registered transformation tasks with their description and whether they
require an LLM.

```bash
audify list-tasks
```

## `audify compare`

Compare a finished audiobook with its source EPUB or PDF: missing, extra and
out-of-order chapters, and total duration against an estimate from the source
word count. See [Audiobook verification](verification.md) for what is checked.

```bash
audify compare book.epub audiobook.m4b
audify compare book.epub audiobook.mp3 --json
```

### Arguments

| Argument         | Description                                  |
|------------------|----------------------------------------------|
| `SOURCE_FILE`    | The EPUB or PDF the audiobook was made from  |
| `AUDIOBOOK_FILE` | The M4B or MP3 to check                      |

### Options

| Option   | Description                                    |
|----------|------------------------------------------------|
| `--json` | Print the report as JSON instead of text       |

## `audify validate-prompt`

Validate a custom prompt file before use.

```bash
audify validate-prompt my-prompt.txt
```

### Arguments

| Argument      | Description                       |
|---------------|-----------------------------------|
| `PROMPT_FILE` | Path to the prompt file to check  |
