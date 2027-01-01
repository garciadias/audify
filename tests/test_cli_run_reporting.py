"""Characterisation tests for what a run prints and exits with.

The two branches of ``cli()`` (a directory run and a single file run) each
print a settings block, a completion banner and a set of error messages.
These tests pin the exact stdout, stderr and exit code of both branches,
with the pipeline mocked at the creator boundary, so that de-duplicating
the branches can be shown not to change what a user sees.
"""

import logging
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import click
import pytest
from click.testing import CliRunner, Result

from audify.cli import cli
from audify.utils import logging_utils, progress
from audify.utils.constants import ollama_model_default, tts_provider_default

WIDTH = 80
RULE = "=" * WIDTH
DIRECTORY_BANNER = "Directory Mode: Processing multiple files".center(WIDTH)
COMPLETION_BANNER = "✓ Audiobook creation complete!".center(WIDTH)
NO_ARTIFACTS_MESSAGE = (
    "No audio artifacts were generated in the output "
    "directory. Check TTS/LLM logs for errors and verify "
    "provider settings."
)
NO_M4B_MESSAGE = (
    "No M4B file was assembled in the output directory, so the run "
    "produced episode audio but no finished audiobook. Check the log "
    "for assembly errors."
)


@pytest.fixture(autouse=True)
def pinned_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Path]:
    """Pin the terminal width and the directory the run's log starts in.

    A run logs into a temporary directory until its work folder exists, so
    the directory is pinned under tmp_path here and the file handler of an
    earlier run is taken off the root logger: with one still installed, this
    run would keep writing to the file that run opened and never open its
    own.
    """
    monkeypatch.setattr(
        os, "get_terminal_size", lambda *args: os.terminal_size((WIDTH, 24))
    )
    monkeypatch.chdir(tmp_path)

    log_dir = tmp_path / "run-log"
    monkeypatch.setattr(logging_utils, "_temporary_log_dir", None)

    def _mkdtemp(*_args: object, **_kwargs: object) -> str:
        log_dir.mkdir(exist_ok=True)
        return str(log_dir)

    monkeypatch.setattr(tempfile, "mkdtemp", _mkdtemp)

    root_logger = logging.getLogger()
    inherited = [
        h for h in root_logger.handlers if isinstance(h, logging.FileHandler)
    ]
    for handler in inherited:
        root_logger.removeHandler(handler)
    try:
        yield log_dir
    finally:
        for handler in [
            h for h in root_logger.handlers if isinstance(h, logging.FileHandler)
        ]:
            root_logger.removeHandler(handler)
            handler.close()
        for handler in inherited:
            root_logger.addHandler(handler)


@pytest.fixture(autouse=True)
def no_leaked_spinner() -> None:
    """Silence spinner threads that an earlier test left running.

    A ProgressIndicator writes its frames to whatever sys.stderr is
    current, so a spinner leaked by another module (today:
    tests/test_audiobook_creator.py::TestAudiobookCreatorCreateSeries,
    which leaves five of them running) prints into the stderr CliRunner
    captures here and makes a byte for byte comparison fail depending on
    which tests ran before.
    """
    progress._stop_all()


@pytest.fixture
def restored_log_handlers() -> Iterator[None]:
    """Undo the handlers a verbose run installs on the root logger.

    configure_logging adds its console handler to the root logger, which
    is global, so without this a verbose case keeps writing into the
    stdout this test captured long after the test has ended.
    """
    root_logger = logging.getLogger()
    handlers_before = list(root_logger.handlers)

    yield

    added = [h for h in root_logger.handlers if h not in handlers_before]
    root_logger.handlers[:] = handlers_before
    for handler in added:
        handler.close()


def _book(tmp_path: Path) -> Path:
    book = tmp_path / "book.epub"
    book.write_text("epub bytes")
    return book


def _book_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "books"
    directory.mkdir()
    (directory / "book.epub").write_text("epub bytes")
    return directory


def _output_with_m4b(tmp_path: Path) -> Path:
    output = tmp_path / "output"
    output.mkdir()
    (output / "book.m4b").write_text("m4b bytes")
    return output


def _empty_output(tmp_path: Path) -> Path:
    output = tmp_path / "output"
    output.mkdir()
    return output


def _work_folder() -> Path:
    """A real work folder for a stand-in creator to name.

    The CLI moves the run's log into the folder the creator named, which a
    bare ``Mock`` answers with another mock.
    """
    folder = Path("work")
    folder.mkdir(exist_ok=True)
    return folder


def _run_file(args: list[str], creator: Mock) -> Result:
    creator.audiobook_path = _work_folder()
    with patch("audify.convert.get_creator", return_value=creator):
        return CliRunner().invoke(cli, args)


def _run_directory(args: list[str], creator: Mock) -> Result:
    creator.audiobook_path = _work_folder()
    with patch("audify.cli.DirectoryAudiobookCreator", return_value=creator):
        return CliRunner().invoke(cli, args)


def _settings_lines(first_line: str, extra: list[str]) -> list[str]:
    """The settings lines themselves, without the rules framing them."""
    return [
        first_line,
        "Language: en",
        f"LLM Model: {ollama_model_default()}",
        f"TTS Provider: {tts_provider_default()}",
        "Task: audiobook",
        "Mode: full",
        *extra,
    ]


def _settings_block(first_line: str, extra: list[str]) -> list[str]:
    return [*_settings_lines(first_line, extra), RULE]


def _completion_block(output: Path, m4b: Path | None) -> list[str]:
    lines = ["", RULE, COMPLETION_BANNER, RULE]
    if m4b is not None:
        lines.append(f"M4B file: {m4b}")
    lines.append(f"Output directory: {output}")
    lines.append(RULE)
    return lines


def _mirrored_completion(
    output: Path, m4b: Path | None, message: str
) -> list[str]:
    """The completion lines as the log mirrors them, in the log's order."""
    lines = ["", RULE, message, f"Output directory: {output}"]
    if m4b is not None:
        lines.append(f"M4B file: {m4b}")
    lines.append(RULE)
    return lines


def _expected(lines: list[str]) -> str:
    return "\n".join(lines) + "\n"


def test_single_file_run_prints_settings_and_completion(tmp_path: Path) -> None:
    """A successful single file run prints a settings block and a banner."""
    book = _book(tmp_path)
    output = _output_with_m4b(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_file([str(book)], creator)

    assert result.exit_code == 0
    assert result.stdout == _expected(
        [
            RULE,
            *_settings_block(f"Source file: {book}", []),
            *_completion_block(output, output / "book.m4b"),
        ]
    )
    assert result.stderr == ""


def test_single_file_run_prints_every_optional_settings_line(tmp_path: Path) -> None:
    """Optional settings lines appear in their documented order."""
    book = _book(tmp_path)
    output = _output_with_m4b(tmp_path)
    prompt_file = tmp_path / "custom.prompt"
    prompt_file.write_text("prompt")
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_file(
        [
            str(book),
            "--prompt-file",
            str(prompt_file),
            "--translate",
            "es",
            "--max-chapters",
            "3",
            "--chapters",
            "1-2",
        ],
        creator,
    )

    assert result.exit_code == 0
    assert result.stdout == _expected(
        [
            RULE,
            *_settings_block(
                f"Source file: {book}",
                [
                    f"Prompt file: {prompt_file}",
                    "Translation: en -> es",
                    "Max episodes: 3",
                    "Chapters: 1-2",
                ],
            ),
            *_completion_block(output, output / "book.m4b"),
        ]
    )


def test_single_file_run_warns_when_chapters_cannot_apply(tmp_path: Path) -> None:
    """--chapters on a non EPUB input prints a warning instead of the list."""
    book = tmp_path / "book.pdf"
    book.write_text("pdf bytes")
    output = _output_with_m4b(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_file([str(book), "--chapters", "1-2"], creator)

    assert result.exit_code == 0
    assert result.stdout == _expected(
        [
            RULE,
            *_settings_block(
                f"Source file: {book}",
                ["Warning: --chapters applies to EPUB only; ignored."],
            ),
            *_completion_block(output, output / "book.m4b"),
        ]
    )


def test_single_file_run_without_an_m4b_fails(tmp_path: Path) -> None:
    """Episode audio and no M4B is an unfinished run, not a complete one.

    Issue #100: the guard accepted any audio file under the output tree, so
    a PDF run that synthesised ``episodes/episode_001.mp3`` and assembled
    nothing printed the completion banner and left with status 0.
    """
    book = _book(tmp_path)
    output = _empty_output(tmp_path)
    (output / "episodes").mkdir()
    (output / "episodes" / "episode_001.mp3").write_text("mp3 bytes")
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_file([str(book)], creator)

    assert result.exit_code == 1
    assert result.stdout == _expected(
        [RULE, *_settings_block(f"Source file: {book}", [])]
    )
    assert result.stderr == _expected(
        [f"Error: {NO_M4B_MESSAGE}", f"Output directory: {output}"]
    )


def test_synthesize_only_run_without_an_m4b_fails(tmp_path: Path) -> None:
    """--synthesize-only assembles the M4B too, so it must produce one."""
    book = _book(tmp_path)
    output = _empty_output(tmp_path)
    (output / "episodes").mkdir()
    (output / "episodes" / "episode_001.mp3").write_text("mp3 bytes")
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_file([str(book), "--synthesize-only"], creator)

    assert result.exit_code == 1
    assert NO_M4B_MESSAGE in result.stderr


def test_synthesize_only_run_with_an_m4b_completes(tmp_path: Path) -> None:
    book = _book(tmp_path)
    output = _output_with_m4b(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_file([str(book), "--synthesize-only"], creator)

    assert result.exit_code == 0
    assert "Mode: synthesize" in result.stdout
    assert f"M4B file: {output / 'book.m4b'}" in result.stdout


def test_single_file_run_without_audio_artifacts_fails(tmp_path: Path) -> None:
    """An output directory with no audio is reported on stderr and exits 1."""
    book = _book(tmp_path)
    output = _empty_output(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_file([str(book)], creator)

    assert result.exit_code == 1
    assert result.stdout == _expected(
        [RULE, *_settings_block(f"Source file: {book}", [])]
    )
    assert result.stderr == _expected(
        [f"Error: {NO_ARTIFACTS_MESSAGE}", f"Output directory: {output}"]
    )


def test_single_file_run_in_process_mode_skips_the_artifact_check(
    tmp_path: Path,
) -> None:
    """--process-only produces no audio, so the artifact check is not applied."""
    book = _book(tmp_path)
    output = _empty_output(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_file([str(book), "--process-only"], creator)

    assert result.exit_code == 0
    assert "Mode: process" in result.stdout
    assert NO_ARTIFACTS_MESSAGE not in result.output


def test_single_file_run_failure_exits_one(tmp_path: Path) -> None:
    """A creator failure prints nothing more on stdout and exits 1."""
    book = _book(tmp_path)
    creator = Mock()
    creator.synthesize.side_effect = RuntimeError("Could not connect to LLM")

    result = _run_file([str(book)], creator)

    assert result.exit_code == 1
    assert result.stdout == _expected(
        [RULE, *_settings_block(f"Source file: {book}", [])]
    )
    assert result.stderr == ""


def test_single_file_run_cancelled_exits_one(tmp_path: Path) -> None:
    """A keyboard interrupt during a single file run exits 1 quietly."""
    book = _book(tmp_path)
    creator = Mock()
    creator.synthesize.side_effect = KeyboardInterrupt()

    result = _run_file([str(book)], creator)

    assert result.exit_code == 1
    assert result.stdout == _expected(
        [RULE, *_settings_block(f"Source file: {book}", [])]
    )


def test_single_file_graph_run_uses_the_graph_and_the_progress_indicator(
    tmp_path: Path,
) -> None:
    """--graph runs the graph between progress start and stop."""
    book = _book(tmp_path)
    output = _output_with_m4b(tmp_path)
    creator = Mock()

    with patch("audify.qa.graph.run_graph", return_value=output) as run_graph:
        result = _run_file([str(book), "--graph"], creator)

    assert result.exit_code == 0
    run_graph.assert_called_once_with(creator)
    creator.synthesize.assert_not_called()
    creator.progress.start.assert_called_once()
    creator.progress.stop.assert_called_once()
    assert result.stdout == _expected(
        [
            RULE,
            *_settings_block(f"Source file: {book}", []),
            *_completion_block(output, output / "book.m4b"),
        ]
    )


def test_directory_run_prints_settings_and_completion(tmp_path: Path) -> None:
    """A successful directory run prints its own banner and the same block."""
    directory = _book_directory(tmp_path)
    output = _output_with_m4b(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_directory([str(directory)], creator)

    assert result.exit_code == 0
    assert result.stdout == _expected(
        [
            RULE,
            DIRECTORY_BANNER,
            RULE,
            *_settings_block(f"Source directory: {directory}", []),
            *_completion_block(output, output / "book.m4b"),
        ]
    )
    assert result.stderr == ""


def test_directory_run_prints_every_optional_settings_line(tmp_path: Path) -> None:
    """The directory branch echoes a --chapters warning instead of the list."""
    directory = _book_directory(tmp_path)
    output = _output_with_m4b(tmp_path)
    prompt_file = tmp_path / "custom.prompt"
    prompt_file.write_text("prompt")
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_directory(
        [
            str(directory),
            "--prompt-file",
            str(prompt_file),
            "--translate",
            "es",
            "--chapters",
            "1-2",
        ],
        creator,
    )

    assert result.exit_code == 0
    assert result.stdout == _expected(
        [
            RULE,
            DIRECTORY_BANNER,
            RULE,
            *_settings_block(
                f"Source directory: {directory}",
                [
                    f"Prompt file: {prompt_file}",
                    "Translation: en -> es",
                    "Warning: --chapters applies to a single EPUB and is ignored "
                    "in directory mode.",
                ],
            ),
            *_completion_block(output, output / "book.m4b"),
        ]
    )


def test_directory_run_without_audio_artifacts_fails(tmp_path: Path) -> None:
    """The directory branch reports a silent run the same way and exits 1."""
    directory = _book_directory(tmp_path)
    output = _empty_output(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_directory([str(directory)], creator)

    assert result.exit_code == 1
    assert result.stdout == _expected(
        [
            RULE,
            DIRECTORY_BANNER,
            RULE,
            *_settings_block(f"Source directory: {directory}", []),
        ]
    )
    assert result.stderr == _expected(
        [f"Error: {NO_ARTIFACTS_MESSAGE}", f"Output directory: {output}"]
    )


def test_directory_run_failure_exits_one(tmp_path: Path) -> None:
    """A creator failure in directory mode prints nothing more and exits 1."""
    directory = _book_directory(tmp_path)
    creator = Mock()
    creator.synthesize.side_effect = RuntimeError("Could not connect to LLM")

    result = _run_directory([str(directory)], creator)

    assert result.exit_code == 1
    assert result.stdout == _expected(
        [
            RULE,
            DIRECTORY_BANNER,
            RULE,
            *_settings_block(f"Source directory: {directory}", []),
        ]
    )
    assert result.stderr == ""


def test_directory_run_cancelled_exits_one(tmp_path: Path) -> None:
    """A keyboard interrupt during a directory run exits 1 quietly."""
    directory = _book_directory(tmp_path)
    creator = Mock()
    creator.synthesize.side_effect = KeyboardInterrupt()

    result = _run_directory([str(directory)], creator)

    assert result.exit_code == 1
    assert result.stdout == _expected(
        [
            RULE,
            DIRECTORY_BANNER,
            RULE,
            *_settings_block(f"Source directory: {directory}", []),
        ]
    )


def test_directory_run_ignores_graph(tmp_path: Path) -> None:
    """--graph has no directory implementation, so the legacy path still runs."""
    directory = _book_directory(tmp_path)
    output = _output_with_m4b(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    with patch("audify.qa.graph.run_graph") as run_graph:
        result = _run_directory([str(directory), "--graph"], creator)

    assert result.exit_code == 0
    run_graph.assert_not_called()
    creator.synthesize.assert_called_once()


def test_mutually_exclusive_modes_are_rejected(tmp_path: Path) -> None:
    """The two mode flags together are reported on stderr with status 1."""
    result = CliRunner().invoke(
        cli, [str(_book(tmp_path)), "--process-only", "--synthesize-only"]
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == (
        "Error: --process-only and --synthesize-only are mutually exclusive.\n"
    )


def test_fidelity_check_without_graph_is_rejected() -> None:
    """--fidelity-check alone is reported on stderr with status 1."""
    result = CliRunner().invoke(cli, ["some-book.epub", "--fidelity-check"])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == "Error: --fidelity-check requires --graph.\n"


def test_missing_input_path_is_rejected(tmp_path: Path) -> None:
    """A path that does not exist is reported on stderr with status 1."""
    missing = tmp_path / "absent.epub"

    result = CliRunner().invoke(cli, [str(missing)])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == f"Error: Path '{missing}' does not exist.\n"


def test_verbose_single_file_run_mirrors_the_whole_settings_block(
    tmp_path: Path, restored_log_handlers: None
) -> None:
    """A verbose file run prints each block before its mirrored copy.

    Under --verbose the log also reaches the console, so the console
    carries every settings line twice: once echoed, once mirrored. The
    assertion is on the mixed console stream, which keeps the order of
    the two passes whichever stream the log handler writes to.
    """
    book = tmp_path / "book.pdf"
    book.write_text("pdf bytes")
    output = _output_with_m4b(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_file([str(book), "--verbose", "--chapters", "3-5"], creator)

    assert result.exit_code == 0
    warning = "Warning: --chapters applies to EPUB only; ignored."
    assert result.output == _expected(
        [
            RULE,
            *_settings_block(f"Source file: {book}", [warning]),
            *_settings_lines(f"Source file: {book}", [warning]),
            *_completion_block(output, output / "book.m4b"),
            *_mirrored_completion(
                output, output / "book.m4b", "Audiobook creation complete!"
            ),
        ]
    )


def test_verbose_directory_run_mirrors_the_whole_settings_block(
    tmp_path: Path, restored_log_handlers: None
) -> None:
    """A verbose directory run mirrors its header and its settings too."""
    directory = _book_directory(tmp_path)
    output = _output_with_m4b(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_directory(
        [str(directory), "--verbose", "--chapters", "2-4"], creator
    )

    assert result.exit_code == 0
    warning = (
        "Warning: --chapters applies to a single EPUB and is ignored "
        "in directory mode."
    )
    header = "Directory Mode: Processing multiple files"
    assert result.output == _expected(
        [
            RULE,
            DIRECTORY_BANNER,
            RULE,
            *_settings_block(f"Source directory: {directory}", [warning]),
            header,
            *_settings_lines(f"Source directory: {directory}", [warning]),
            *_completion_block(output, output / "book.m4b"),
            *_mirrored_completion(
                output,
                output / "book.m4b",
                "Directory audiobook creation complete!",
            ),
        ]
    )


def test_single_file_run_keeps_a_creator_click_error_on_the_logging_arm(
    tmp_path: Path,
) -> None:
    """A Click exception out of the creator is reported like any failure.

    Only the missing artifacts error of the run reporting bypasses the
    arm that absorbs creator failures, so a creator raising a Click
    exception still exits 1 with nothing on stderr instead of reaching
    Click's own handler, its status 2 and its usage block.
    """
    book = _book(tmp_path)
    creator = Mock()
    creator.synthesize.side_effect = click.UsageError("bad usage from creator")

    result = _run_file([str(book)], creator)

    assert result.exit_code == 1
    assert result.stdout == _expected(
        [RULE, *_settings_block(f"Source file: {book}", [])]
    )
    assert result.stderr == ""


def test_directory_run_keeps_a_creator_click_error_on_the_logging_arm(
    tmp_path: Path,
) -> None:
    """The directory branch absorbs a creator's Click exception as well."""
    directory = _book_directory(tmp_path)
    creator = Mock()
    creator.synthesize.side_effect = click.BadParameter("bad value from creator")

    result = _run_directory([str(directory)], creator)

    assert result.exit_code == 1
    assert result.stdout == _expected(
        [
            RULE,
            DIRECTORY_BANNER,
            RULE,
            *_settings_block(f"Source directory: {directory}", []),
        ]
    )
    assert result.stderr == ""


def test_single_file_run_keeps_its_log_in_the_work_folder(tmp_path: Path) -> None:
    """The run's log moves into the work folder and is not reported as stray.

    A run used to write audify.log into the directory it was started from,
    which is the one thing left that made a run depend on where it ran.
    """
    book = _book(tmp_path)
    output = _output_with_m4b(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_file([str(book)], creator)

    assert result.exit_code == 0
    assert "Log file:" not in result.output
    assert (tmp_path / "work" / "audify.log").exists()
    assert not (tmp_path / "audify.log").exists()


def test_directory_run_keeps_its_log_in_the_output_folder(tmp_path: Path) -> None:
    """A directory run moves the log into the folder of the directory run."""
    directory = _book_directory(tmp_path)
    output = _output_with_m4b(tmp_path)
    creator = Mock()
    creator.synthesize.return_value = str(output)

    result = _run_directory([str(directory)], creator)

    assert result.exit_code == 0
    assert (tmp_path / "work" / "audify.log").exists()


def test_a_run_without_a_work_folder_reports_where_its_log_is(
    tmp_path: Path, pinned_runtime: Path
) -> None:
    """A run that fails before the creator exists says where its records are."""
    book = _book(tmp_path)

    with patch(
        "audify.convert.get_creator", side_effect=RuntimeError("no reader")
    ):
        result = CliRunner().invoke(cli, [str(book)])

    assert result.exit_code == 1
    assert result.stderr == f"Log file: {pinned_runtime / 'audify.log'}\n"
    assert "no reader" in (pinned_runtime / "audify.log").read_text()
