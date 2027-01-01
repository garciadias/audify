# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is Audify

Audify converts ebooks (EPUB, PDF, TXT) into audiobooks using Kokoro TTS and LLM-powered script generation (local Ollama or commercial APIs via LiteLLM).

## Common Commands

All task commands are defined in `pyproject.toml` under `[tool.taskipy.tasks]` and run via `task`:

```bash
task test          # format + mypy + pytest with coverage + html report
task integration-test  # socket-bound and docker-backed tests (deselected from task test)
task format        # ruff check ./audify ./tests --fix
task run book.epub # basic TTS conversion (audify book.epub --task direct)
task audiobook book.epub  # LLM-powered audiobook (audify book.epub --task audiobook)
task up            # docker compose up
```

Run a single test file:

```bash
uv run pytest tests/test_audiobook_creator.py
```

Type checking alone:

```bash
mypy ./audify ./tests --ignore-missing-imports
```

## Architecture

**Pipeline:** CLI → Creator → Synthesizer → Reader

- **Run settings** (`audify/run_settings.py`): `RunSettings` is built once at each entry point (`RunSettings.for_book` in the CLI, `for_upload` in the REST API) and passed to the creator; its `delivery` (`NoDelivery` or `PublishTo`) decides whether a run publishes. `convert.get_creator(file_extension, settings)` only picks the creator class
- **Readers** (`audify/readers/`): Extract text from EPUB and PDF via the abstract `Reader` interface in `audify/domain/reader.py`; TXT and MD input is read inline by `DirectoryAudiobookCreator.process_text_file`
- **AudiobookCreator** (`audify/audiobook_creator.py`): Orchestrates LLM script generation. `LLMClient` routes to Ollama or commercial APIs based on `api:` model prefix (e.g., `api:deepseek/deepseek-chat`). Subclasses: `AudiobookEpubCreator`, `AudiobookPdfCreator`; `DirectoryAudiobookCreator` is a separate class that builds one creator per input file
- **Synthesizers** (`audify/text_to_speech.py`): Convert text to speech via Kokoro API. Base class `BaseSynthesizer` with format-specific subclasses
- **Library** (`audify/library/`): `resolve.py` resolves Book metadata (override, Source ebook, catalogues, LLM inference) for every caller; `assembly.py` turns Episodes into one M4B or into Parts (`assemble_audio` returns `AssembledAudio`); `publish.py` decides a Publish with `plan_publish` and carries it out with `apply_publish`; `adopt.py` publishes old outputs through the same plan
- **Audio processing** (`audify/utils/audio.py`, `audify/utils/m4b_builder.py`): combines audio files and runs FFmpeg for the assembly module

**External services** (via `docker-compose.yml`):

- Kokoro TTS API on port 8887 (GPU)
- Ollama LLM on port 11434 (GPU)
- faster-whisper STT API on port 8888 (GPU) — backs the QA pipeline's boundary-sampling fidelity check (`audify/qa/stt.py`). Set `STT_MOCK=true` to bypass the model load.

**Commercial API support**: Keys loaded from `.keys` file by `audify/utils/api_keys.py`, configured through `CommercialAPIConfig` in `audify/utils/api_config.py`, routed via LiteLLM.

## Code Quality

- Linter: ruff (rules: I, F, E, W, PT)
- Type checker: mypy
- Python: 3.11–3.13
- Package manager: uv
- CI: GitHub Actions runs `uv run task test` on Python 3.11, and `uv run task integration-test` in a separate job

## Modifying code

When modifying code, ensure to:

1. Follow existing code style and conventions
2. Add or update tests in `tests/` to cover new functionality
3. Run `task format` and `task test` to ensure code quality
4. Update documentation in `README.md` or `docs/` as needed
5. Commit changes with clear messages referencing related issues or features, NEVER co-sign commits or PRs
