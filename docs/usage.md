# Usage

## Basic TTS Conversion

Convert ebooks directly to audio without LLM processing:

```bash
# EPUB to audiobook (direct TTS, no LLM)
audify book.epub --task direct

# PDF to audio
audify document.pdf --task direct

# Specify language (affects voice selection and TTS)
audify book.epub --task direct --language pt

# Translate content (text is translated before TTS)
audify book.epub --task direct --translate es

# Combined: source language with translation
audify book.epub --task direct --language en --translate es

# Choose TTS provider
audify book.epub --task direct --tts-provider openai
```

### Understanding --language and --translate

- **`--language`** (or `-l`): The language the book is written in. Without `--translate` it is also the audio's language. Default: `en` (English); set it for any other language. It is what the run believes, so it wins over the language the file itself declares, which many ebooks get wrong: both the narration and the titles follow `-l` and `--translate`, and the library item records the language the run read.
- **`--translate`** (or `-t`): Translates the text to a target language before TTS synthesis.
  - Example: `--language en --translate es` means "extract English text, translate to Spanish, then synthesize Spanish speech"
  - Uses the `--llm-model` LLM (local Ollama or commercial API) for the translation
  - Translating into the language the run already reads (`--language en --translate en`) is no translation: nothing is sent to the model and the item is the book itself, with no `[en]` folder and no `translated-from` tag.
  - For a single book, the book's title, subtitle, description and chapter titles are translated too, so the player shows the chapters in the language it speaks; the description ends with the original title. Translations are kept in `translations.<lang>.json` in the book's work folder, where they can be corrected between runs: titles under `texts`, keyed by the text they translate, and the description under `fields` by its field name, with the text it was translated from. A file written by an earlier version is migrated when it is read, so nothing is translated twice. A directory run takes its chapter titles from the file names and writes them to the markers unchanged.

#### Translation Examples

```bash
# Translate an English book to Spanish audio
audify english-book.epub --task direct --language en --translate es

# Portuguese book to French audio
audify book.epub --task direct --language pt --translate fr

# A Chinese book narrated in English (set the source language)
audify chinese-book.epub --task direct --language zh --translate en
```

## LLM-Powered Audiobook Generation

Use an LLM to transform text into engaging audiobook scripts before TTS:

```bash
# Default audiobook style (--task audiobook is the default)
audify book.epub

# Limit chapters
audify book.epub --max-chapters 5

# Narrate only some chapters, numbered as in the table of contents audify
# prints (e.g. skip front and back matter). A --chapters run writes to its own
# folder, such as <book>_chapters_7-20, so it never reuses the full book's
# episode files; rerunning the same selection resumes it.
audify book.epub --chapters 7-20
audify book.epub --chapters 3,5,9-11

# Custom voice and language
audify book.epub --voice af_bella --language en

# With translation (LLM processes source text, then script is translated for synthesis)
audify book.epub --translate pt

# Full workflow: extract as English, LLM processes English text, translate script to Spanish, synthesize
audify book.epub --language en --translate es -m "api:deepseek/deepseek-chat"
```

:::{note}
When using `--translate` with audiobook generation, the LLM processes the extracted text in the source language to generate the script, then that script is translated to the target language before synthesis. This ensures the LLM has access to the original text for best results.
:::

### Using commercial LLM APIs

```bash
# DeepSeek
audify book.epub -m "api:deepseek/deepseek-chat"

# Any other LiteLLM provider: api:<provider>/<model>
audify book.epub -m "api:anthropic/<model>"
audify book.epub -m "api:openai/<model>"
audify book.epub -m "api:gemini/<model>"
```

See [Commercial APIs](commercial-apis.md) for API key setup.

## Task System

Use the `--task` flag to control how the LLM transforms your text:

```bash
# Audiobook style (default)
audify book.epub --task audiobook

# Podcast/lecture style
audify book.epub --task podcast

# Summary
audify book.epub --task summary

# Guided meditation
audify book.epub --task meditation

# Classroom lecture
audify book.epub --task lecture

# Custom prompt file
audify book.epub --prompt-file my-prompt.txt
```

See [Tasks](tasks.md) for details on creating custom tasks.

## Two-Stage Workflow (Process / Synthesize)

For large books or when iterating on scripts, you can split audiobook creation
into two stages:

```bash
# Stage 1: Extract text and generate LLM scripts (no TTS)
audify book.epub --process-only

# Review or edit generated scripts in data/output/[book_name]/scripts/

# Stage 2: Synthesise audio from saved scripts
audify book.epub --synthesize-only
```

This is useful when:

- You want to review or manually edit scripts before synthesising
- TTS service is temporarily unavailable
- You want to re-synthesise with a different voice or provider without re-running the LLM

The `--process-only` flag also saves a `chapter_titles.json` alongside the scripts so that `--synthesize-only` can reconstruct chapter metadata.

### Resumability

If a run is interrupted, re-running the same command will skip episodes whose
MP3 files already exist. This applies to both full runs and the two-stage
workflow. A `--chapters` run resumes from its own folder, so pass the same
`--chapters` value to every stage. To redo a chapter of the full book, delete
its `episodes/episode_NNN.mp3` (and the script, to regenerate it) and rerun
the full command.

## Directory Processing

Process multiple files into a single audiobook:

```bash
# All supported files in a directory
audify path/to/articles/

# With translation
audify path/to/articles/ --translate es
```

**Supported file types**: EPUB, PDF, TXT, MD

Each file becomes a separate episode with a synthesized title, and all episodes are combined into a single M4B audiobook with chapter markers.

## Listing Available Options

```bash
# List available tasks
audify list-tasks

# Validate a custom prompt file
audify validate-prompt my-prompt.txt

# List languages
audify --list-languages

# List TTS voices
audify --list-voices

# List TTS models
audify --list-models

# List TTS providers
audify --list-tts-providers
```

## Output Structure

Every run, `--task direct` included, writes one work folder per book under
the work directory (`--output`, `data/output` in a checkout):

```text
data/output/[book_name]/
    episodes/
        episode_001.mp3
        episode_002.mp3
    scripts/
        episode_001_script.txt
        original_text_001.txt
        chapter_titles.json
    chapters.txt
    audify.log
    book_name.m4b          # or book_name_part1.m4b, book_name_part2.m4b, ...
```

`[book_name]` is the book's own title, cleaned for the filesystem, on both
commands, so one book has one work folder however it was narrated. A book
whose ebook declares no title is named after its file instead, and a
directory run is named after the directory.

A PDF source produces the same artifacts as an EPUB: the episode audio, the
M4B assembled from it and, when `--library-root` is given, a Library item.

## When a run is reported as failed

A default run and a `--synthesize-only` run both finish by assembling the
M4B, so both are only complete when one exists. A run that wrote episode
audio but assembled nothing leaves with status 1 and says so:

```text
Error: No M4B file was assembled in the output directory, so the run
produced episode audio but no finished audiobook. Check the log for
assembly errors.
```

`--process-only` stops before synthesis on purpose and is exempt from both
that check and the one for audio files in general.
