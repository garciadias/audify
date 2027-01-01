# Contributing

We welcome contributions! Here's how to get started.

## Development Setup

```bash
git clone https://github.com/garciadias/audify.git
cd audify
uv venv
source .venv/bin/activate
uv sync --group dev
```

## Development Workflow

### 1. Create a branch

```bash
git checkout -b feature/your-feature
```

### 2. Make changes

Follow existing code style and conventions. Add type hints and docstrings.
The [Design Conventions](#design-conventions) below are what reviews check
against; read them before a first change.

### 3. Run checks

```bash
task format    # Lint and auto-fix with ruff
task test      # Run pytest with coverage + mypy
```

`task test` leaves out the tests that bind sockets or need the docker compose
stack. Run those with:

```bash
task integration-test
```

### 4. Submit a PR

- Ensure all tests pass
- Update documentation if needed
- Write a clear PR description

## Task Commands

Defined in `pyproject.toml`:

```bash
task test      # Format + mypy + pytest with coverage
task integration-test # Socket-bound and docker-backed tests
task format    # ruff check --fix
task run book.epub       # Basic TTS conversion (audify book.epub --task direct)
task audiobook book.epub # LLM-powered audiobook (audify book.epub --task audiobook)
task api       # Start REST API (dev mode)
task up        # Start Kokoro, Ollama and STT with Docker
```

Run a single test file:

```bash
uv run pytest tests/test_audiobook_creator.py
```

Type checking alone:

```bash
mypy ./audify ./tests --ignore-missing-imports
```

## Code Quality

- **Linter**: ruff (rules: I, F, E, W, PT)
- **Type checker**: mypy
- **Python**: 3.11--3.13
- **Package manager**: uv
- **CI**: GitHub Actions runs `uv run task test` on Python 3.11, and `uv run task integration-test` in a separate job

## Design Conventions

These are the rules reviews apply to audify. Each one comes from a defect
this repository actually had, so they are worth following before you argue
with them. `CONTEXT.md` holds the vocabulary (Run, Episode, Part, Library
item, Rendition) and the invariants they protect.

### Construction and tests

- Build objects through their real constructor. `tests/fixtures/creators.py`
  has `make_creator` for creators; never `object.__new__` or `Cls.__new__`.
  A test that skips `__init__` invents its own attribute subset, so the
  constructor contract goes untested.
- Do not add a production default for a shape only a test can produce.
  `__init__` sets every attribute; `getattr(self, "name", default)` hides a
  real gap, such as a run with an unset provider narrating with a default
  instead of failing. A mutable class attribute is the same trap: initialise
  it in `__init__`.
- Patch boundaries you do not own (the speech API, the LLM, the filesystem).
  Patching the object under test's own privates freezes its call graph, so
  the suite goes red for refactors that change nothing and green for ones
  that break the contract.
- Assert on the artifact, not on the call. "The M4B has three chapter marks"
  survives a refactor; `mock_append.assert_called_once()` does not. Keep call
  assertions for effects you cannot observe, such as "no request was made".
- Tests write only under `tmp_path`, change the environment only through
  `monkeypatch`, never sleep for real, and carry the `integration` marker
  when they bind a socket, start a thread or shell out. Settings that
  `audify/utils/constants.py` reads while it is imported are cleared in the
  root `conftest.py` module body, because a per test fixture runs too late
  for a value already captured as a default argument.
- Prove a test can fail: break the line it covers and watch it go red. Patch
  a name where it is looked up (`audify.audiobook_creator.EpubReader`), not
  where it is defined, or the mock never applies.
- Name a test module after the production module it tests, and put the second
  copy of any builder in `tests/fixtures/`.

### One place per decision

- One orchestrator per workflow. The CLI and the REST app translate input and
  format output, nothing more; `RunSettings` is built once at the entry point
  and passed in.
- The second copy of a block is the moment to extract it. M4B assembly lives
  in `audify/library/assembly.py`, Book metadata resolution in
  `audify/library/resolve.py`, the narration length heuristic in
  `audify/utils/narration.py`.
- One retry policy, one parser per configuration file, one health check and
  one declared home per tuning knob. A knob readable only by its tests is a
  knob nobody can tune: document it in `docs/configuration.md`.
- Derive every consequence of a decision from one value. A work folder name
  and the Library item identity computed separately will disagree, and then
  a re publish cannot find its own item.

### Interfaces

- Ask the object instead of testing its type. Readers implement the interface
  in `audify/domain/reader.py`; the QA graph declares what it needs from a
  creator as a Protocol in `audify/qa/creator.py`. An `isinstance` check
  against a concrete class usually means the interface is missing a member.
- Never call another module's underscore names. If you need one, it is
  interface, so promote it.
- A producer returns what it produced; callers never glob the work folder for
  it, because a glob cannot tell a fresh file from a stale one.
- Closed sets are enums, and data travels in typed fields, never on a `str`
  subclass that the next transformation drops.
- Names say what a thing does, and fields match their contents.

### State, errors and edges

- Settings arrive as arguments. The environment is not a message bus,
  importing a module has no side effects, and logging is configured once at
  the entry point with explicit levels.
- A guard compares against the declared limit, never a literal.
- Catch what you expect, classify errors by type and never by message text,
  and raise typed errors instead of returning `bool` or `None`.
- Never turn an exception into a user facing artifact. An LLM failure saved
  as the script gets narrated aloud.
- Library code returns; only entry points print or prompt, and every prompt
  has a non interactive answer.
- An accepted option reaches the code that honours it, or the run refuses it
  where the option is parsed.

### Changing code

- A refactor commit changes nothing observable: output, exit codes, files
  written, warnings. Pin the current behaviour with tests, commit them green,
  then refactor. A behaviour change is its own `fix:` or `feat:` commit that
  names the bug.
- A bug found while cleaning is reported, not folded into the cleanup.
- Delete code whose only callers are its own tests, after grepping the symbol
  in code, tests, docs, task commands and strings.
- Docs and code describe the same system. Update `README.md`, `docs/` and
  `CONTEXT.md` in the same commit as the change they describe.
- A docstring that promises behaviour is a test: write it, or delete the
  promise.

### Design audit

Reviews run a design audit over `audify/` and `tests/` and compare its counts
against the base branch. It counts the shapes above: attributes defaulted
with `getattr` rather than set in `__init__`, `hasattr(self, ...)`, tests
that bypass the constructor, tests that patch their own privates, calls into
another module's privates, library code that prints its input, settings read
outside the configuration module, and the ruff rules the gate does not fail
on (blind `except Exception`, function complexity, argument count, commented
out code, `raise` inside `except` without `from`).

None of these counts may grow on a branch. They are a direction of travel,
not a score: a count that rises needs a reason in the pull request, and the
established way to lower one is to fix the code it points at rather than to
silence the check.

## Project Structure

```text
audify/
    cli.py                  # CLI entry point (audify PATH, publish, compare, ...)
    run_settings.py         # RunSettings: one run's settings, built at each entry point
    convert.py              # Picks the creator class for a file
    audiobook_creator.py    # LLMClient + AudiobookCreator and its subclasses
    text_to_speech.py       # TTS synthesizers
    translate.py            # Text translation
    verify.py               # Audiobook verification (audify compare)
    domain/                 # The Reader interface
    readers/                # EPUB and PDF readers
    library/                # Metadata resolution, Part assembly, publishing, adopt
    qa/                     # LangGraph QA pipeline and the STT client
    prompts/                # Task/prompt system
    runtime/                # Container path handling
    utils/                  # Audio, config, API keys, text utilities
    api/                    # REST API
scripts/                    # STT and Qwen3-TTS service apps, maintenance scripts
tests/
    test_*.py               # Unit and integration tests
    fixtures/               # Test fixtures
docs/                       # Sphinx documentation
```
