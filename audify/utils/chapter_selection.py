"""Chapter selection helpers.

The CLI accepts a compact 1-based selection spec so that a run can cover a
subset of the chapters a reader extracted, for example the main text of an
EPUB without its front and back matter::

    --chapters 7-20
    --chapters 3,5,9-11
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_SPEC_TOKEN = re.compile(r"^(\d+)(?:-(\d+))?$")


def parse_chapter_selection(spec: str | None) -> list[int] | None:
    """Parse a selection spec into a sorted list of 1-based indices.

    Accepts comma separated items, each either a single chapter (``7``) or an
    inclusive range (``7-20``). Returns ``None`` for an empty spec, which means
    "no selection" (all chapters). Raises ``ValueError`` on malformed input
    such as ``0``, ``5-3`` or ``abc``.
    """
    if spec is None or not spec.strip():
        return None

    selected: set[int] = set()
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            raise ValueError(f"Empty item in chapter selection: {spec!r}")

        match = _SPEC_TOKEN.match(token)
        if not match:
            raise ValueError(
                f"Invalid chapter selection item {token!r}: expected N or N-M"
            )

        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) is not None else start
        if start < 1:
            raise ValueError(f"Chapter numbers are 1-based, got {start}")
        if end < start:
            raise ValueError(f"Invalid range {token!r}: end is before start")

        selected.update(range(start, end + 1))

    return sorted(selected)


def select_chapters(chapters: list[str], selection: list[int] | None) -> list[str]:
    """Return the chapters picked by *selection*, preserving reader order.

    Out of range indices are ignored; callers that want to warn about them can
    compare ``len(selection)`` with the result length.
    """
    if not selection:
        return chapters

    keep = set(selection)
    return [
        chapter
        for position, chapter in enumerate(chapters, start=1)
        if position in keep
    ]


def filter_chapters(
    chapters: list[str],
    selection: list[int] | None,
    max_chapters: int | None,
) -> list[str]:
    """Apply a ``--chapters`` selection, then the ``--max-chapters`` cap.

    Selected chapters keep reader order and become episodes 1..N. Numbers
    past the end of the book are logged and ignored; a selection that keeps
    nothing raises ``ValueError``, since narrating an empty book is never
    what was asked for.
    """
    if selection:
        total = len(chapters)
        beyond = [n for n in selection if n > total]
        if beyond:
            logger.warning(
                f"Ignoring chapter numbers beyond the {total} extracted: {beyond}"
            )
        chapters = select_chapters(chapters, selection)
        if not chapters:
            raise ValueError(
                f"Chapter selection {format_chapter_selection(selection)} "
                f"matches none of the {total} extracted chapters"
            )
        logger.info(f"Chapter selection keeps {len(chapters)} of {total} chapters")
    if max_chapters:
        chapters = chapters[:max_chapters]
    return chapters


def format_chapter_selection(selection: list[int]) -> str:
    """Render a selection in compact form: [3, 7, 8, 9] -> "3,7-9"."""
    ranges: list[list[int]] = []
    for n in sorted(set(selection)):
        if ranges and n == ranges[-1][1] + 1:
            ranges[-1][1] = n
        else:
            ranges.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)
