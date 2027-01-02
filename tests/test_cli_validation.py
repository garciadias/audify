"""What a run refuses when its input cannot honour an option it was given.

audify parses one set of options for every input, so the table in
:mod:`audify.cli_validation` is the only statement of which options a kind of
input cannot honour. These tests walk that table entry by entry, so an option
listed there is refused in practice and not only written down, and they pin the
single message a run prints when several offending options are typed together.
"""

from pathlib import Path
from unittest.mock import patch

import click
import pytest
from click.testing import CliRunner, Result

from audify.cli import cli
from audify.cli_validation import UNSUPPORTED_OPTIONS, CliOption, InputKind
from tests.fixtures.creators import stub_creator

# A value for each table option that takes one. Click says which options are
# flags, so only the ones with a value need naming here.
SAMPLE_VALUES = {
    "--max-chapters": "1",
    "--chapters": "1-2",
    "--library-root": "library",
}

TABLE_ENTRIES = [
    pytest.param(kind, option, id=f"{kind.name.lower()}{option.flag}")
    for kind, unsupported in UNSUPPORTED_OPTIONS.items()
    for option in unsupported.options
]


def _input_of(kind: InputKind, tmp_path: Path) -> Path:
    """An existing input of *kind* for the CLI to be pointed at."""
    if kind is InputKind.DIRECTORY:
        directory = tmp_path / "books"
        directory.mkdir()
        (directory / "book.epub").write_text("epub bytes")
        return directory
    book = tmp_path / "book.epub"
    book.write_text("epub bytes")
    return book


def _cli_parameter(name: str) -> click.Parameter:
    """The Click parameter a table entry names, so a rename is caught here."""
    for parameter in cli.params:
        if parameter.name == name:
            return parameter
    raise AssertionError(f"the CLI has no parameter named {name!r}")


def _argv(option: CliOption, tmp_path: Path) -> list[str]:
    """The command line words that give *option*, value included."""
    parameter = _cli_parameter(option.parameter)
    if getattr(parameter, "is_flag", False):
        return [option.flag]
    value = SAMPLE_VALUES.get(option.flag)
    assert value is not None, f"name a sample value for {option.flag}"
    if isinstance(parameter.type, click.Path):
        value = str(tmp_path / value)
    return [option.flag, value]


def _output_with_m4b(tmp_path: Path) -> Path:
    output = tmp_path / "output"
    output.mkdir()
    (output / "book.m4b").write_text("m4b bytes")
    return output


def _run(args: list[str], tmp_path: Path) -> Result:
    """Invoke the CLI with both creators and the graph replaced by doubles."""
    creator = stub_creator(tmp_path / "work")
    creator.synthesize.return_value = str(_output_with_m4b(tmp_path))
    with (
        patch(
            "audify.cli.DirectoryAudiobookCreator", return_value=creator
        ) as directory_creator,
        patch("audify.convert.get_creator", return_value=creator) as file_creator,
        patch("audify.qa.graph.run_graph") as run_graph,
    ):
        result = CliRunner().invoke(cli, args)
    result.directory_creator = directory_creator  # type: ignore[attr-defined]
    result.file_creator = file_creator  # type: ignore[attr-defined]
    result.run_graph = run_graph  # type: ignore[attr-defined]
    return result


def _errors(result: Result) -> list[str]:
    """The error lines of a refused run, without the log file note."""
    return [line for line in result.stderr.splitlines() if line.startswith("Error:")]


@pytest.mark.parametrize(("kind", "option"), TABLE_ENTRIES)
def test_every_table_entry_names_a_real_cli_option(
    kind: InputKind, option: CliOption
) -> None:
    """A table entry names an option the CLI parses, spelled as it is typed."""
    parameter = _cli_parameter(option.parameter)

    assert option.flag in parameter.opts


@pytest.mark.parametrize(("kind", "option"), TABLE_ENTRIES)
def test_an_option_the_input_cannot_honour_is_refused(
    kind: InputKind, option: CliOption, tmp_path: Path
) -> None:
    """Each listed option stops the run before anything is built."""
    source = _input_of(kind, tmp_path)

    result = _run([str(source), *_argv(option, tmp_path)], tmp_path)

    assert result.exit_code != 0
    assert _errors(result) == [
        f"Error: {UNSUPPORTED_OPTIONS[kind].message([option.flag])}"
    ]
    assert option.flag in result.stderr
    result.directory_creator.assert_not_called()  # type: ignore[attr-defined]
    result.file_creator.assert_not_called()  # type: ignore[attr-defined]
    result.run_graph.assert_not_called()  # type: ignore[attr-defined]


def test_every_offending_option_is_named_in_one_message(tmp_path: Path) -> None:
    """Six options a directory cannot honour produce one message, not six."""
    directory = _input_of(InputKind.DIRECTORY, tmp_path)

    result = _run(
        [
            str(directory),
            "--graph",
            "--fidelity-check",
            "--max-chapters",
            "1",
            "--chapters",
            "1-2",
            "--library-root",
            str(tmp_path / "library"),
            "--replace-item",
        ],
        tmp_path,
    )

    assert result.exit_code == 1
    assert _errors(result) == [
        "Error: A directory input cannot honour --graph, --fidelity-check, "
        "--max-chapters, --chapters, --library-root, --replace-item. A folder "
        "of files is narrated as one episode per file, so it has no chapters "
        "to select or count; the graph pipeline and its fidelity check "
        "narrate one book; and a folder of mixed files has no Book key, so it "
        "has no Library item to publish or replace. Drop the option, or name "
        "a single file."
    ]


def test_a_directory_run_without_the_refused_options_is_accepted(
    tmp_path: Path,
) -> None:
    """The options a directory run does honour are not caught by the table."""
    directory = _input_of(InputKind.DIRECTORY, tmp_path)

    result = _run(
        [str(directory), "--translate", "es", "--save-text", "--confirm"],
        tmp_path,
    )

    assert result.exit_code == 0
    result.directory_creator.assert_called_once()  # type: ignore[attr-defined]


def test_a_configured_library_root_does_not_refuse_a_directory_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUDIFY_LIBRARY_ROOT is a standing setting, not an option of this run.

    The run still publishes nothing, which is the rule a folder of files has
    always had; it is not a reason to refuse the run.
    """
    monkeypatch.setenv("AUDIFY_LIBRARY_ROOT", str(tmp_path / "library"))
    directory = _input_of(InputKind.DIRECTORY, tmp_path)

    result = _run([str(directory)], tmp_path)

    assert result.exit_code == 0
    creator = result.directory_creator  # type: ignore[attr-defined]
    assert creator.call_args.kwargs["settings"].publishes is False


def test_the_fidelity_check_is_refused_without_the_graph(tmp_path: Path) -> None:
    """The pair rule is checked in the same place, for any kind of input."""
    book = _input_of(InputKind.FILE, tmp_path)

    result = _run([str(book), "--fidelity-check"], tmp_path)

    assert result.exit_code == 1
    assert _errors(result) == ["Error: --fidelity-check requires --graph."]
    result.file_creator.assert_not_called()  # type: ignore[attr-defined]
