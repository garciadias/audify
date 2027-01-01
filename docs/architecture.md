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

- `EpubReader` -- EPUB with chapter detection
- `PdfReader` -- PDF documents

Abstract interface: `audify/domain/reader.py`

TXT and MD files do not go through a reader. `DirectoryAudiobookCreator`
opens them inline (`process_text_file`), so the `Reader` interface covers
EPUB and PDF only.

### Task System (`audify/prompts/`)

- `PromptManager` -- Loads built-in and custom prompts
- `TaskRegistry` -- Maps task names to `TaskConfig` (prompt + LLM params)
- Built-in prompts stored as text files in `audify/prompts/builtin/`

### AudiobookCreator (`audify/audiobook_creator.py`)

Orchestrates LLM script generation:

- `LLMClient` -- Routes to Ollama or commercial APIs (via LiteLLM)
  - `generate_script()` -- Accepts any prompt + LLM params
  - `generate_audiobook_script()` -- Backward-compatible wrapper
- `AudiobookCreator` -- Base class for LLM-powered audiobook creation
- `AudiobookEpubCreator` / `AudiobookPdfCreator` -- Format-specific subclasses
- `DirectoryAudiobookCreator` -- Multi-file processing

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

- `BaseSynthesizer` -- Manages TTS config, sentence splitting, WAV/MP3 conversion
- `EpubSynthesizer` / `PdfSynthesizer` -- Direct TTS (no LLM)
- `VoiceSamplesSynthesizer` -- Voice comparison tool

Sentence splitting keeps short chapter headings with the following text.
Western punctuation needs trailing whitespace to split a sentence, so decimal
numbers and dotted initials stay intact. CJK punctuation such as `。` also
splits sentences without a space.

### Audio Processing (`audify/utils/`)

- `audio.py` -- Combines audio, format conversion
- `m4b_builder.py` -- FFmpeg metadata, chapter markers, M4B assembly

### Part assembly (`audify/library/assembly.py`)

Turns the ordered audio of a run into the finished files: one M4B while the
book fits inside the duration limit, otherwise ordered Parts, each carrying
the book's tags and its track number. Returns the Parts, the book's one
continuous chapter list and what failed; publishing is the caller's step.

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

Configured via `docker-compose.yml`:

- **Kokoro TTS** -- Port 8887 (GPU)
- **Ollama LLM** -- Port 11434 (GPU)

Commercial APIs (no Docker needed):

- LLM: DeepSeek, Claude, GPT-4, Gemini (via LiteLLM)
- TTS: OpenAI, AWS Polly, Google Cloud TTS
