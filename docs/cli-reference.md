# CLI Reference

## Synopsis

```bash
audify [OPTIONS] [PATH]
audify publish --adopt --library-root DIR [OPTIONS]
audify compare SOURCE_FILE AUDIOBOOK_FILE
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
| `--llm-model`    | `-m`   | LLM model name. Prefix with `api:` for a commercial API (e.g. `api:deepseek/deepseek-chat`) | `magistral:24b` |
| `--llm-base-url` |        | Base URL for local Ollama API                                       | `http://localhost:11434` |
| `--max-chapters` | `-mc`  | Maximum chapters to process (EPUB only)                             |                     |
| `--chapters`     | `-ch`  | Chapters to narrate, e.g. `7-20` or `3,5,9-11` (EPUB only; applied before `--max-chapters`) | all chapters |
| `--output`       | `-o`   | Work directory the book's folder is created in                      | `data/output` in a checkout |
| `--save-text`    | `-st`  | Save extracted or generated text to a file                          |                     |
| `--confirm`      | `-y`   | Skip confirmation prompts                                           |                     |
| `--warn-stop`    | `-ws`  | Prompt before continuing when a [verification check](verification.md) finds a short episode or a chapter mismatch | |
| `--process-only` |        | Only extract text and generate scripts (no TTS). Use `--synthesize-only` later to produce audio. |  |
| `--synthesize-only` |     | Skip extraction/script generation; synthesise audio from previously saved scripts (requires a prior `--process-only` run). | |
| `--graph`        |        | Run the LangGraph pipeline instead of the default orchestrator (experimental; see [the QA graph](graph.md)). Honours `--process-only` and `--synthesize-only` | off |
| `--fidelity-check` |      | With `--graph`: transcribe the head and tail of each Episode through the [STT service](configuration.md#speech-to-text-service) and re-synthesize a chapter that looks truncated, up to 3 attempts. Turns itself off when no STT service answers | off |
| `--verbose`      |        | Also show log records on the console (they always go to `audify.log` in the book's [work folder](configuration.md#where-the-log-file-is)) | |

### Library options

| Option            | Description                                                        | Default |
|-------------------|--------------------------------------------------------------------|---------|
| `--library-root`  | Folder the audiobook server scans; a finished book is published there as a Library item. Must be separate from `--output`. Env: `AUDIFY_LIBRARY_ROOT` | not published |
| `--replace-item`  | Replace the book's Library item even when it was made from other chapters | off |
| `--enrich` / `--no-enrich` | Fill empty book metadata from the public catalogues and the run's LLM. `AUDIFY_METADATA_LOOKUP=0` turns both lookups off for every run | on when the run publishes |

### Options a directory input refuses

When `PATH` is a directory, audify narrates the folder as one episode per file.
Six options belong to a single book and a folder cannot honour any of them:

| Option | Why a folder cannot honour it |
|--------|-------------------------------|
| `--graph` | The graph pipeline narrates one book; a directory run uses the default orchestrator |
| `--fidelity-check` | Runs inside the graph pipeline only |
| `--max-chapters` | A folder has no chapters to count; each file is one episode |
| `--chapters` | A folder has no chapters to select |
| `--library-root` | A folder of mixed files has no Book key, so it has no Library item |
| `--replace-item` | There is no Library item to replace |

Any of them given with a directory is refused before the run starts, with one
message naming every offending option and exit status 1, instead of being
accepted and then ignored. Every other option applies to a directory as it does
to a single file.

`AUDIFY_LIBRARY_ROOT` in the environment is a setting of the machine, not an
option this run typed, so it never refuses a directory run; the run publishes
nothing, which is the rule for a folder either way.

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

# Use a commercial LLM with local Kokoro TTS
audify book.epub --llm-model api:deepseek/deepseek-chat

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

| Option      | Description                                    |
|-------------|------------------------------------------------|
| `--json`    | Print the report as JSON instead of text       |
| `--verbose` | Show the detailed comparison                   |

When `AUDIOBOOK_FILE` sits in a Library item whose `.audify.json` records
missing Episodes, the verdict reads INCOMPLETE and names them.

## `audify publish --adopt`

Turn outputs made before Library items existed (an M4B left in the work
directory) into Library items, without new TTS. Without `--apply` it only
prints the plan. The README's [adopting section](https://github.com/garciadias/audify#adopting-books-made-before-library-items-existed)
explains how outputs are paired with their ebooks.

```bash
audify publish --adopt --library-root ~/Audiobooks --ebooks ~/Documents/Books
audify publish --adopt --apply --library-root ~/Audiobooks --ebooks ~/Documents/Books \
    --narrator "Kokoro (af_bella)"
```

| Option            | Short | Description | Default |
|-------------------|-------|-------------|---------|
| `--adopt`         |       | Required: adopt old outputs | |
| `--library-root`  |       | Required: folder the audiobook server scans. Env: `AUDIFY_LIBRARY_ROOT` | |
| `--output`        | `-o`  | Folder holding the old outputs (the work directory) | `data/output` |
| `--ebooks`        |       | Folder to search for the source EPUB/PDF files (repeatable) | |
| `--narrator`      |       | Narrator label, e.g. `Kokoro (af_bella)`; taken as given, and a label of another shape is reported | |
| `--infer`         |       | Also infer an empty description, genres, tags and subtitle with the LLM | off |
| `--llm-model`     | `-m`  | With `--infer`: the LLM model | `magistral:24b` |
| `--llm-base-url`  |       | With `--infer`: the LLM API | `http://localhost:11434` |
| `--replace-item`  |       | Re-publish over a Library item made from other chapters; the adopted output's old M4B is then removed | off |
| `--apply`         |       | Carry out the plan | off |

## `audify validate-prompt`

Validate a custom prompt file before use.

```bash
audify validate-prompt my-prompt.txt
```

### Arguments

| Argument      | Description                       |
|---------------|-----------------------------------|
| `PROMPT_FILE` | Path to the prompt file to check  |
