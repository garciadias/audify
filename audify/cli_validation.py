"""Which options a kind of input cannot honour, refused where they are parsed.

audify parses one set of options for every input, but a folder of files and a
single book are not the same run: the graph pipeline, the chapter scope and the
Library item all belong to one book, and a directory run has none of them.
Accepting such an option and then dropping it tells the person who typed it
that the run did what they asked, so this module holds the table of what each
kind of input cannot honour and the one refusal that names every offender. A
new option is listed here instead of growing a warning of its own next to the
branch that drops it.

Only options typed on the command line are refused. A standing setting such as
``AUDIFY_LIBRARY_ROOT`` describes the machine, not this run, so a directory run
on a machine that has a Library root still runs (and still publishes nothing,
which is :meth:`~audify.run_settings.RunSettings.for_directory`'s rule).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import click
from click.core import ParameterSource


class InputKind(Enum):
    """What kind of input a run was pointed at."""

    DIRECTORY = "directory"
    FILE = "file"

    @classmethod
    def of(cls, path: Path) -> "InputKind":
        """The kind *path* names, whether or not it exists yet.

        A path that does not exist is a file, so the run is refused for the
        missing path rather than for the options a directory cannot honour.
        """
        return cls.DIRECTORY if path.is_dir() else cls.FILE


@dataclass(frozen=True)
class CliOption:
    """One option of the main command: how it is typed, how Click names it."""

    flag: str
    parameter: str


@dataclass(frozen=True)
class UnsupportedOptions:
    """The options one kind of input cannot honour, and why it cannot.

    Attributes:
        subject: how the refusal names the input, as a sentence opens.
        reason: why the run cannot honour them, and what to do instead.
        options: the options themselves, in the order they are reported.
    """

    subject: str
    reason: str
    options: tuple[CliOption, ...]

    def message(self, flags: list[str]) -> str:
        """The one refusal naming *flags*, which are this entry's options."""
        return f"{self.subject} cannot honour {', '.join(flags)}. {self.reason}"


# The table: for each kind of input, the options it cannot honour. Everything
# the main command parses and is not listed here applies to every input.
UNSUPPORTED_OPTIONS: dict[InputKind, UnsupportedOptions] = {
    InputKind.DIRECTORY: UnsupportedOptions(
        subject="A directory input",
        reason=(
            "A folder of files is narrated as one episode per file, so it has "
            "no chapters to select or count; the graph pipeline and its "
            "fidelity check narrate one book; and a folder of mixed files has "
            "no Book key, so it has no Library item to publish or replace. "
            "Drop the option, or name a single file."
        ),
        options=(
            CliOption("--graph", "graph"),
            CliOption("--fidelity-check", "fidelity_check"),
            CliOption("--max-chapters", "max_chapters"),
            CliOption("--chapters", "chapter_selection"),
            CliOption("--library-root", "library_root"),
            CliOption("--replace-item", "replace_item"),
        ),
    ),
}


def reject_unusable_options(ctx: click.Context, kind: InputKind) -> None:
    """Refuse, in one message, every option this run cannot honour.

    Two rules live here, both about an option that would otherwise be
    accepted and dropped: the options *kind* cannot honour at all
    (:data:`UNSUPPORTED_OPTIONS`), and the fidelity check, which has no
    pipeline to run in unless the graph was asked for too.

    Raises:
        click.ClickException: naming every offending option. Click prints it
            on stderr and the run leaves with status 1, before it has built a
            creator or printed a settings block.
    """
    unsupported = UNSUPPORTED_OPTIONS.get(kind)
    if unsupported is not None:
        offenders = [
            option.flag
            for option in unsupported.options
            if _given_on_the_command_line(ctx, option.parameter)
        ]
        if offenders:
            raise click.ClickException(unsupported.message(offenders))

    if ctx.params.get("fidelity_check") and not ctx.params.get("graph"):
        raise click.ClickException("--fidelity-check requires --graph.")


def _given_on_the_command_line(ctx: click.Context, parameter: str) -> bool:
    """Whether *parameter* was typed, rather than defaulted or configured."""
    return ctx.get_parameter_source(parameter) is ParameterSource.COMMANDLINE
