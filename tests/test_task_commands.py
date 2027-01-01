"""The taskipy shortcuts in pyproject.toml hand their arguments to the CLI."""

import shlex
import tomllib
from pathlib import Path

import pytest

from audify.cli import cli

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _task_argv(name: str) -> list[str]:
    """The audify arguments a task runs, after `uv run audify`."""
    tasks = tomllib.loads(PYPROJECT.read_text())["tool"]["taskipy"]["tasks"]
    argv = shlex.split(tasks[name])
    assert argv[:3] == ["uv", "run", "audify"], tasks[name]
    return argv[3:]


@pytest.mark.parametrize(
    ("task", "expected_task"), [("run", "direct"), ("audiobook", "audiobook")]
)
def test_a_task_narrates_the_file_it_is_given(task, expected_task):
    """`task run my.epub` reaches the CLI as the book to narrate.

    taskipy appends the caller's arguments to the task's command, so a task
    that names a file of its own makes the caller's file an unknown command.
    """
    context = cli.make_context("audify", _task_argv(task) + ["my.epub"])

    assert context.params["path"] == "my.epub"
    assert context.params["task"] == expected_task
    assert not context.protected_args
