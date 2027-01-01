# Architecture

## Overview

```text
                        CLI / REST API
                             |
                    +--------v--------+
                    |   Task System   |
                    | (PromptManager, |
                    |  TaskRegistry)  |
                    +--------+--------+
                             |
              +--------------+--------------+
              |                             |
     +--------v--------+          +--------v--------+
     |   Direct TTS    |          |   LLM Pipeline  |
     | (EpubSynth,     |          | (AudiobookCreator|
     |  PdfSynth)      |          |  + LLMClient)   |
     +--------+--------+          +--------+--------+
              |                             |
              |                    +--------v--------+
              |                    |  LLM Providers  |
              |                    | Ollama | Cloud   |
              |                    +-----------------+
              |                             |
              +-------------+---------------+
                            |
                   +--------v--------+
                   |  TTS Providers  |
                   | Kokoro | OpenAI |
                   | AWS    | Google |
                   | Qwen             |
                   +--------+--------+
                            |
                   +--------v--------+
                   | Audio Assembly  |
                   | (M4B builder,  |
                   |  AudioProcessor)|
                   +-----------------+
```

## Pipeline

**CLI** -> **Creator** -> **Synthesizer** -> **Reader**

### Readers (`audify/readers/`)

Extract text from source files:

- `EpubReader`: EPUB with chapter detection
- `PdfReader`: PDF documents

Abstract interface: `audify/domain/reader.py`

A reader's `cleaned_text` keeps the line structure of the source: the
audiobook cleaning downstream (`clean_text_for_audiobook`) strips figure
labels at the start of a line and truncates a reference block under its
heading line, and the LLM chunker splits on the blank lines between
paragraphs. Whitespace is collapsed once, at the end of that cleaning, by
`collapse_whitespace` in `audify/utils/text.py`.

TXT and MD files do not go through a reader. `DirectoryAudiobookCreator`
opens them inline (`process_text_file`), so the `Reader` interface covers
EPUB and PDF only.

### Task System (`audify/prompts/`)

- `PromptManager`: Loads built-in and custom prompts
- `TaskRegistry`: Maps task names to `TaskConfig` (prompt + LLM params)
- Built-in prompts stored as text files in `audify/prompts/builtin/`

### AudiobookCreator (`audify/audiobook_creator.py`)

Orchestrates LLM script generation:

- `LLMClient`: Routes to Ollama or commercial APIs (via LiteLLM)
  - `generate_script()`: Accepts any prompt + LLM params
  - `generate_audiobook_script()`: Backward-compatible wrapper
- `AudiobookCreator`: Base class for LLM-powered audiobook creation
- `AudiobookEpubCreator` / `AudiobookPdfCreator`: Format-specific subclasses
- `DirectoryAudiobookCreator`: Multi-file processing

Every creator is built from one `RunSettings` (`audify/run_settings.py`) and
nothing else: `AudiobookEpubCreator(settings=settings)`. The entry points build
that value (`RunSettings.for_book` for the command line, `for_upload` for the
REST API, `for_directory` for a folder of files and `inner_run` for one file of
one), so the source file, the defaults and the rules between settings live in
one place. Each adapter owns the rules of its own door: the command line falls
back to the configured Library root, an upload publishes only into the root its
request names, and a directory run publishes nothing at all.

### Synthesizers (`audify/text_to_speech.py`)

Convert text to speech via TTS providers:

- `BaseSynthesizer`: Manages TTS config, sentence splitting, WAV/MP3 conversion
- `EpubSynthesizer` / `PdfSynthesizer`: Direct TTS (no LLM)
- `VoiceSamplesSynthesizer`: Voice comparison tool

Sentence splitting keeps short chapter headings with the following text.
Western punctuation needs trailing whitespace to split a sentence, so decimal
numbers and dotted initials stay intact. CJK punctuation such as `。` also
splits sentences without a space.

### Audio Processing (`audify/utils/`)

- `audio.py`: Combines audio, format conversion
- `m4b_builder.py`: FFmpeg metadata, chapter markers, M4B assembly

### Part assembly (`audify/library/assembly.py`)

Turns the ordered audio of a run into the finished files: one M4B while the
book fits inside the duration limit, otherwise ordered Parts, each carrying
the book's tags and its track number. Returns the Parts, the book's one
continuous chapter list and what failed; publishing is the caller's step.

### Library delivery (`audify/library/`)

- `resolve.py`: `resolve_book_metadata` resolves a book's metadata for every
  caller, in order: the `metadata.override.json`, the Source ebook, the public
  catalogues, then LLM inference
- `assembly.py`: `assemble_audio` turns Episodes into one M4B or into Parts
  and returns an `AssembledAudio`
- `publish.py`: `plan_publish` decides a Publish before anything is written,
  and `apply_publish` carries it out
- `adopt.py`: `plan_adoption` and `adopt` publish old outputs through the same
  plan
- `translation.py`: translates and caches a translated run's titles

A run's `RunSettings.delivery` (`NoDelivery` or `PublishTo`) decides whether
it publishes at all; `convert.get_creator(file_extension, settings)` only
picks the creator class.

### QA pipeline (`audify/qa/`)

`run_graph(creator)` drives a creator through the LangGraph pipeline
(`docs/graph.md` has the topology). What it needs from a creator is declared
in `audify/qa/creator.py` as the `QaCreator` Protocol: the eighteen members
every node reads or sets without a default. Nothing inherits from it; the
graph's state types its `creator` field as the Protocol, so the type checker
catches a node reading something no creator has. A dozen further names
(`mode`, `fidelity_check`, `wer_threshold`, `llm_client`, `stt_client` and
the rest) are read through `getattr` with a default and are deliberately not
in the Protocol, so a creator without them still runs. `AudiobookCreator`
satisfies the interface; `DirectoryAudiobookCreator` does not and is narrated
by its own path.

## External Services

Configured via `docker-compose.yml`, one profile each (see
[Docker Services](configuration.md#docker-services)):

- **Ollama**: port 11434 (GPU); the Script and translation LLMs, and Phonon speech
- **Kokoro TTS**: port 8887 (GPU)
- **Qwen3-TTS**: port 8890 (GPU)
- **Speech to text** (faster-whisper): port 8888 (GPU); backs the QA
  pipeline's boundary-sampling fidelity check (`audify/qa/stt.py`).
  `STT_MOCK=true` skips the model load
- **Audify API**: port 8000

Commercial APIs (no Docker needed):

- LLM: DeepSeek, Claude, GPT, Gemini and the rest of LiteLLM's providers.
  Keys are read from `.keys` by `audify/utils/api_keys.py` and configured
  through `CommercialAPIConfig` in `audify/utils/api_config.py`
- TTS: OpenAI, AWS Polly, Google Cloud TTS
