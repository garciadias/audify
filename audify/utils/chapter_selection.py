"""Chapter selection helpers.

The CLI accepts a compact 1-based selection spec so that a run can cover a
subset of the chapters a reader extracted, for example the main text of an
EPUB without its front and back matter::

    --chapters 7-20
    --chapters 3,5,9-11
"""

from __future__ import annotations

import hashlib
import logging
import re

logger = logging.getLogger(__name__)

_SPEC_TOKEN = re.compile(r"^(\d+)(?:-(\d+))?$")

# No book has this many chapters. Bounding each number also bounds the work a
# range can cause: "1-999999999" would otherwise materialise a billion ints,
# and the spec also arrives unauthenticated through POST /audiobook.
MAX_CHAPTER_NUMBER = 10_000


def parse_chapter_selection(spec: str | None) -> list[int] | None:
    """Parse a selection spec into a sorted list of 1-based indices.

    Accepts comma separated items, each either a single chapter (``7``) or an
    inclusive range (``7-20``). Returns ``None`` for an empty spec, which means
    "no selection" (all chapters). Raises ``ValueError`` on malformed input
    such as ``0``, ``5-3``, ``abc`` or a number above
    :data:`MAX_CHAPTER_NUMBER`. Spaces are allowed anywhere: ``7 - 20, 3``.
    """
    if spec is None or not spec.strip():
        return None

    selected: set[int] = set()
    for raw in spec.split(","):
        token = re.sub(r"\s+", "", raw)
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
        if end > MAX_CHAPTER_NUMBER:
            raise ValueError(
                f"Chapter number {end} is above the limit of {MAX_CHAPTER_NUMBER}"
            )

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


def kept_chapter_numbers(
    total: int, selection: list[int] | None, max_chapters: int | None
) -> list[int]:
    """Return the book's chapter numbers that :func:`filter_chapters` keeps.

    Episodes are numbered 1..N after filtering; this maps each episode back
    to its chapter number in the book, for display.
    """
    numbers = list(range(1, total + 1))
    if selection:
        keep = set(selection)
        numbers = [n for n in numbers if n in keep]
    if max_chapters:
        numbers = numbers[:max_chapters]
    return numbers


def label_titles_with_book_numbers(
    titles: list[str], numbers: list[int] | None
) -> list[str]:
    """Prefix each title with its chapter number in the book, for display.

    Only used when a selection is active, so a table of contents printed by a
    ``--chapters`` run still shows the numbers ``--chapters`` takes.
    """
    if not numbers or len(numbers) != len(titles):
        return titles
    return [f"(ch. {n}) {title}" for n, title in zip(numbers, titles)]


def selection_folder_suffix(selection: list[int] | None) -> str:
    """Suffix for the output folder of a run with a chapter selection.

    Episodes are numbered 1..N within a run and resumed by that number, so a
    selection must not share a folder with the full book or with another
    selection: ``--chapters 3,5`` would otherwise reuse the full run's
    episode_001.mp3 and episode_002.mp3 (chapters 1 and 2) as chapters 3
    and 5. Rerunning the same selection lands in the same folder and resumes.
    """
    if not selection:
        return ""
    compact = format_chapter_selection(selection).replace(",", "_")
    if len(compact) > 40:
        digest = hashlib.sha1(compact.encode()).hexdigest()[:10]
        compact = f"{selection[0]}-{selection[-1]}_{digest}"
    return f"_chapters_{compact}"


# A <book>_chapters_<selection> work folder (see selection_folder_suffix).
SELECTION_SUFFIX_RE = re.compile(r"_chapters_\d[\da-f_-]*$")
# A selection too long for a folder name: first-last plus a digest.
_DIGEST_FORM = re.compile(r"^\d+-\d+_[0-9a-f]{10}$")


def folder_selection(name: str) -> str | None:
    """Best guess at the selection a work folder named *name* was made from.

    ``novel_chapters_3_5_9-11`` gives "3,5,9-11" and a folder without the
    suffix gives None (the whole book). It is a guess: ``--max-chapters``
    never appears in a folder name, so a ``--max-chapters 3`` run reads as
    the whole book and ``--chapters 2-14 --max-chapters 5`` as "2-14". A
    long selection stays in the folder's digest form ("1-59_d64cbb5ea2"),
    which :func:`same_selection` matches to the list it stands for.
    """
    match = SELECTION_SUFFIX_RE.search(name)
    if match is None:
        return None
    spec = match.group(0)[len("_chapters_") :]
    if _DIGEST_FORM.match(spec):
        return spec
    try:
        numbers = parse_chapter_selection(spec.replace("_", ","))
    except ValueError:
        return spec
    return format_chapter_selection(numbers) if numbers else spec


def same_selection(a: str | None, b: str | None) -> bool:
    """Whether two recorded selections name the same chapters.

    Labels are canonical, so equal strings are the same selection; the
    digest form of a long selection equals the list it was made from.
    """
    if a == b:
        return True
    if a is None or b is None:
        return False
    for digest, label in ((a, b), (b, a)):
        if _DIGEST_FORM.match(digest) and not _DIGEST_FORM.match(label):
            try:
                numbers = parse_chapter_selection(label)
            except ValueError:
                return False
            suffix = selection_folder_suffix(numbers)
            return suffix[len("_chapters_") :] == digest
    return False


def selection_label(
    selection: list[int] | None, max_chapters: int | None
) -> str | None:
    """The chapters a run asked for, in canonical form; None for the whole book.

    ``--chapters 2-14`` gives "2-14" and ``--max-chapters 3`` gives "1-3".
    It is what the run requested, not a count of what the book has, so it is
    the same in every mode (a synthesize-only run never reads the chapters).
    Recorded in the Item manifest, it keeps a partial run from replacing
    a Library item made from different chapters.
    """
    if selection:
        numbers = sorted(set(selection))
    elif max_chapters:
        numbers = list(range(1, max_chapters + 1))
    else:
        return None
    if max_chapters:
        numbers = numbers[:max_chapters]
    return format_chapter_selection(numbers)


def format_chapter_selection(selection: list[int]) -> str:
    """Render a selection in compact form: [3, 7, 8, 9] -> "3,7-9"."""
    ranges: list[list[int]] = []
    for n in sorted(set(selection)):
        if ranges and n == ranges[-1][1] + 1:
            ranges[-1][1] = n
        else:
            ranges.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)
