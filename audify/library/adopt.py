"""Adopt: turn outputs made before Library items existed into Library items.

Old runs left ``<output>/<name>/<name>.m4b`` (or a loose ``<output>/X.m4b``)
next to the run's working files, with no book tags. Adopting one pairs it
with its Source ebook, resolves its Book metadata the way a run does (see
:mod:`audify.library.resolve`), writes the tags, ``metadata.json`` and the
Item manifest, and publishes a Library item, all without new TTS.

Pairing: an ebook whose cleaned file name equals the output's name is a
candidate (``get_file_name_title``); candidates with different Book keys are
ambiguous and none is used. ``_partN`` outputs of one book become its Parts.
A run names its work folder after the book's title
(:func:`audify.library.metadata.work_folder_name`), so an output whose
title differs from its ebook's file name pairs with nothing until one of
the two is renamed.

After the Library item exists, only the old M4B (and a loose ``cover.jpg``)
is removed: the old folder is the book's work directory and keeps its
scripts, episodes and reports. Adopting is a dry run unless ``apply`` is set.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from ebooklib import epub

from audify.library.catalogue import default_catalogues, lookup_enabled
from audify.library.identity import (
    ItemIdentity,
    book_key_from_epub,
    book_key_from_text,
    epub_spine_text,
)
from audify.library.inference import Generate
from audify.library.metadata import (
    BookMetadata,
    title_from_filename,
)
from audify.library.publish import (
    MANIFEST,
    ChapterMark,
    PublishAction,
    PublishPlan,
    PublishRequest,
    apply_publish,
    plan_publish,
)
from audify.library.rendition import Rendition
from audify.library.resolve import BookSource, Enrichment, resolve_book_metadata
from audify.utils.chapter_selection import SELECTION_SUFFIX_RE, folder_selection
from audify.utils.m4b_builder import run_ffmpeg
from audify.utils.text import get_file_name_title

logger = logging.getLogger(__name__)

EBOOK_SUFFIXES = (".epub", ".pdf")
# Old outputs are Book renditions: the audiobook task is the one Audify ran.
ADOPTED_TASK = "audiobook"
_PART_RE = re.compile(r"^(?P<base>.+?)_part(?P<n>\d+)$")
# A --chapters run writes to <book>_chapters_<selection> (see
# chapter_selection.selection_folder_suffix); its book is <book>.
_SELECTION_RE = SELECTION_SUFFIX_RE


@dataclass(frozen=True)
class Adoption:
    """What an adoption may use besides the old output itself.

    Args:
        narrators: The Narrator to record, as the person running the
            adoption named it (``publish --narrator``).
        infer: Rung 2 of Metadata enrichment (``publish --infer``). ``None``,
            the default, leaves an adoption offline apart from the catalogue
            lookup: adopting a whole output folder would otherwise depend on
            a running LLM for every book in it.
        scratch_dir: Where a cover found now is written. It never goes into
            the old output folder (ADR-0003); ``None`` makes a temporary one.
    """

    narrators: Sequence[str] = ()
    infer: Optional[Generate] = None
    scratch_dir: Optional[Path] = None

    def enrichment(self) -> Enrichment:
        """The rungs of Metadata enrichment this adoption may use."""
        if not lookup_enabled():
            return Enrichment(infer=self.infer)
        return Enrichment(catalogues=default_catalogues(), infer=self.infer)


@dataclass
class OldOutput:
    """One book's old output: its name, its M4B(s) and its work folder."""

    name: str
    audio: list[Path]
    work_dir: Optional[Path]  # None for a loose M4B at the top of the output


@dataclass
class AdoptPlan:
    """One old output's adoption: what Publish will do, plus what is removed.

    The publishing decisions all live in *publish*, so the dry run prints the
    change a later ``--apply`` makes, down to the files it deletes.
    """

    output: OldOutput
    publish: PublishPlan
    ebook: Optional[Path]
    identity: ItemIdentity
    note: str = ""
    removals: list[Path] = field(default_factory=list)

    @property
    def metadata(self) -> BookMetadata:
        return self.publish.request.metadata

    @property
    def target(self) -> Path:
        """The Library item folder, relative to the Library root."""
        return self.publish.target

    @property
    def files(self) -> list[str]:
        """Every file the item will hold from this run, written or kept."""
        return [*self.publish.writes, *self.publish.keeps]

    @property
    def cover(self) -> Optional[Path]:
        return self.publish.request.cover

    @property
    def selection(self) -> Optional[str]:
        """The chapters of a ``--chapters`` run, None for the whole book."""
        return self.publish.request.selection


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _base_and_part(name: str) -> tuple[str, int]:
    match = _PART_RE.match(name)
    return (match["base"], int(match["n"])) if match else (name, 0)


def find_old_outputs(output_dir: Path) -> list[OldOutput]:
    """Old outputs under *output_dir*, ``_partN`` siblings grouped as Parts."""
    found: dict[str, list[tuple[int, Path, Optional[Path]]]] = {}
    for entry in sorted(output_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if (
            entry.is_file()
            and entry.suffix == ".m4b"
            and not entry.name.endswith(".tmp.m4b")
        ):
            # Audify appends _partN after limiting the work name. Including it
            # in that limit again would give each part a different digest.
            base, part = _base_and_part(entry.stem)
            if part:
                base = get_file_name_title(base)
            else:
                base, part = _base_and_part(get_file_name_title(entry.stem))
            found.setdefault(base, []).append((part, entry, None))
        elif entry.is_dir() and not (entry / MANIFEST).exists():
            for m4b in sorted(entry.glob("*.m4b")):
                if m4b.name.endswith(".tmp.m4b"):
                    continue
                base, part = _base_and_part(entry.name)
                if part == 0:
                    _, part = _base_and_part(m4b.stem)
                found.setdefault(base, []).append((part, m4b, entry))
    outputs = []
    for name, items in sorted(found.items()):
        items.sort(key=lambda t: (t[0], t[1].name))
        work_dirs = [w for _, _, w in items if w is not None]
        outputs.append(
            OldOutput(
                name=name,
                audio=[p for _, p, _ in items],
                work_dir=work_dirs[0] if work_dirs else None,
            )
        )
    return outputs


def index_ebooks(dirs: Sequence[Path]) -> dict[str, list[Path]]:
    """EPUB and PDF files under *dirs*, by cleaned file name."""
    index: dict[str, list[Path]] = {}
    for directory in dirs:
        if not directory.is_dir():
            logger.warning(f"Ebook folder not found: {directory}")
            continue
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() in EBOOK_SUFFIXES and path.is_file():
                index.setdefault(get_file_name_title(path.stem), []).append(path)
    return index


def _book_key(ebook: Path) -> str:
    if ebook.suffix.lower() == ".pdf":
        from audify.readers.pdf import PdfReader

        return book_key_from_text(PdfReader(ebook).cleaned_text)
    return book_key_from_epub(ebook)


def match_ebook(name: str, index: dict[str, list[Path]]) -> tuple[Optional[Path], str]:
    """The Source ebook for an old output named *name*, and why if none."""
    candidates = index.get(name, [])
    if not candidates:
        return None, "unmatched"
    keys: dict[str, Path] = {}
    for path in candidates:
        try:
            keys.setdefault(_book_key(path), path)
        except Exception as e:
            logger.warning(f"Cannot read {path}: {e}")
    if len(keys) > 1:
        names = ", ".join(str(p) for p in keys.values())
        return None, f"unmatched (ambiguous: {names})"
    if not keys:
        return None, "unmatched (unreadable ebook)"
    return next(iter(keys.values())), ""


def ebook_text(ebook: Path) -> str:
    """The book's own text, for rung 2 of Metadata enrichment.

    A PDF is read through its reader; an EPUB's spine is the same text the
    Book key is computed from, so a book that failed to parse there fails
    here too, and resolution leaves the inferred fields empty.
    """
    if ebook.suffix.lower() == ".pdf":
        from audify.readers.pdf import PdfReader

        return PdfReader(ebook).cleaned_text
    return epub_spine_text(epub.read_epub(str(ebook)))


def match_output_ebook(
    name: str, index: dict[str, list[Path]]
) -> tuple[Optional[Path], str]:
    """The Source ebook for an output named *name*, and why if none.

    The output's own name is tried first, so an ebook whose name ends like a
    selection (``Book Chapters 3``) keeps matching; only then is a
    ``--chapters`` suffix dropped (``novel_chapters_2-4`` is ``novel``).
    """
    ebook, note = match_ebook(name, index)
    if ebook is None and note == "unmatched":
        book_name = _SELECTION_RE.sub("", name)
        if book_name != name:
            return match_ebook(book_name, index)
    return ebook, note


def read_chapters(m4b: Path, offset: float = 0.0) -> list[ChapterMark]:
    """Embedded chapters of *m4b*, shifted by *offset* seconds."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_chapters",
                str(m4b),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        chapters = json.loads(result.stdout).get("chapters", [])
    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
        json.JSONDecodeError,
    ) as e:
        logger.warning(f"Cannot read chapters of {m4b.name}: {e}")
        return []
    return [
        ChapterMark(
            str(c.get("tags", {}).get("title") or f"Chapter {i + 1}"),
            offset + float(c["start_time"]),
            offset + float(c["end_time"]),
        )
        for i, c in enumerate(chapters)
    ]


def _duration(m4b: Path) -> float:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(m4b),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return 0.0


def retag(m4b: Path, dest: Path, tags: dict[str, str]) -> Path:
    """Copy *m4b* to *dest* with *tags*, keeping audio, chapters and cover."""
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(m4b),
        "-map",
        "0",
        "-map_chapters",
        "0",
        "-c",
        "copy",
    ]
    for key, value in tags.items():
        command += ["-metadata", f"{key}={value}"]
    command += ["-f", "mp4", str(dest)]
    run_ffmpeg(command)
    return dest


def plan_adoption(
    library_root: Path,
    output: OldOutput,
    ebook_index: dict[str, list[Path]],
    adoption: Adoption = Adoption(),
) -> AdoptPlan:
    scratch_dir = adoption.scratch_dir or Path(tempfile.mkdtemp(prefix="audify-adopt-"))
    ebook, note = match_output_ebook(output.name, ebook_index)
    narrators = list(adoption.narrators)
    old_cover = None
    if output.work_dir is not None and (output.work_dir / "cover.jpg").exists():
        old_cover = output.work_dir / "cover.jpg"
    resolved = resolve_book_metadata(
        BookSource(
            ebook=ebook,
            work_dir=output.work_dir,
            narrators=narrators,
            # The old output folder is named after the book, by its title or,
            # on a run made before that, by the ebook's file name.
            fallback_title=title_from_filename(
                Path(_SELECTION_RE.sub("", output.name))
            ),
            # The old run's cover wins; a cover found now is written beside
            # the run's other working files, never into the output folder.
            cover=old_cover,
            cover_dir=scratch_dir / output.name,
            # Rung 2 reads the book itself, so it needs the ebook's text.
            text=(lambda: ebook_text(ebook)) if ebook is not None else None,
        ),
        adoption.enrichment(),
    )
    metadata = resolved.metadata
    cover = resolved.cover
    if ebook is None:
        # No ebook, so no Book key: the first audio file identifies the item.
        book_key = f"audio:{_sha256(output.audio[0])}"
    else:
        book_key = _book_key(ebook)

    # An old output is the book itself: Adopt never infers a Derived work or a
    # translation from a folder name, which would write a guess into the Item
    # identity, the one field a wrong guess cannot be walked back from.
    rendition = Rendition(
        metadata=metadata,
        folder_title=metadata.title,
        include_ebook=ebook is not None,
        task=ADOPTED_TASK,
    )
    # The old M4B files stand in for the retagged copies apply_adoption
    # publishes: they are the same number of files in the same order, which is
    # all the planned names depend on.
    publish = plan_publish(
        PublishRequest(
            library_root=library_root,
            rendition=rendition,
            audio=output.audio,
            book_key=book_key,
            source_ebook=ebook,
            cover=cover,
            selection=folder_selection(output.name),
            manifest_extra={
                "provenance": dict(metadata.provenance),
                "adopted_from": [str(p) for p in output.audio],
            },
        )
    )
    identity = publish.identity
    if identity is None:  # unreachable: every branch above sets a Book key
        raise ValueError(f"no Book key for {output.name}")
    if publish.existing is not None and _SELECTION_RE.search(output.name):
        # A --chapters run is part of the book: published over the item, it
        # would replace the whole audiobook, and adopting removes the old
        # M4B, so the full book would be gone from both places.
        raise ValueError(
            "a --chapters run of a book that already has a Library item "
            f"({publish.target}); not replacing it"
        )
    if publish.action is PublishAction.REFUSE:
        raise ValueError(f"{publish.refusal}; not replacing it")

    removals = list(output.audio)
    if output.work_dir is not None and (output.work_dir / "cover.jpg").exists():
        removals.append(output.work_dir / "cover.jpg")
    return AdoptPlan(
        output=output,
        publish=publish,
        ebook=ebook,
        identity=identity,
        note=note,
        removals=removals,
    )


def apply_adoption(library_root: Path, plan: AdoptPlan) -> Path:
    """Publish *plan*'s Library item, then remove the old M4B(s) and cover."""
    total = len(plan.output.audio)
    staged: list[Path] = []
    chapters: list[ChapterMark] = []
    offset = 0.0
    try:
        for n, m4b in enumerate(plan.output.audio, start=1):
            tags = plan.metadata.m4b_tags(
                track=n if total > 1 else None,
                total_tracks=total if total > 1 else None,
            )
            staged.append(retag(m4b, m4b.with_name(f".{m4b.stem}.adopt.m4b"), tags))
            chapters += read_chapters(m4b, offset)
            offset += _duration(m4b)
        # The retagged copies are what goes into the Library, and the chapter
        # list can only be read once they exist; everything else was decided
        # when the plan was made.
        item = apply_publish(
            plan_publish(
                replace(plan.publish.request, audio=staged, chapters=chapters)
            )
        )
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
    # Only now that the item exists: the old copies go, the work folder stays.
    for path in plan.removals:
        path.unlink(missing_ok=True)
    return item


def format_plan(plan: AdoptPlan) -> str:
    lines = [f"{', '.join(str(p) for p in plan.output.audio)}"]
    lines.append(f"  ebook:  {plan.ebook or plan.note}")
    lines.append(plan.publish.describe(indent="  "))
    lines += [f"  remove: {path}" for path in plan.removals]
    return "\n".join(lines)


def adopt(
    output_dir: Path,
    library_root: Path,
    ebook_dirs: Sequence[Path],
    apply: bool = False,
    narrators: Optional[list[str]] = None,
    echo: Callable[[str], Any] = print,
    infer: Optional[Generate] = None,
) -> list[AdoptPlan]:
    """Plan (and with *apply*, carry out) the adoption of *output_dir*.

    *infer* runs rung 2 of Metadata enrichment for each adopted book; without
    it an adoption makes no LLM call at all.
    """
    outputs = find_old_outputs(output_dir)
    index = index_ebooks(ebook_dirs)
    plans: list[AdoptPlan] = []
    scratch = Path(tempfile.mkdtemp(prefix="audify-adopt-"))
    adoption = Adoption(
        narrators=list(narrators or []), infer=infer, scratch_dir=scratch
    )
    try:
        _adopt_all(library_root, outputs, index, adoption, apply, echo, plans)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    unmatched = [p for p in plans if p.ebook is None]
    echo(
        f"\n{len(plans)} old output(s), {len(unmatched)} without an ebook. "
        + ("Applied." if apply else "Dry run: nothing changed; add --apply.")
    )
    return plans


def _adopt_all(
    library_root: Path,
    outputs: list[OldOutput],
    index: dict[str, list[Path]],
    adoption: Adoption,
    apply: bool,
    echo: Callable[[str], Any],
    plans: list[AdoptPlan],
) -> None:
    """Plan each output, and apply it before the scratch folder (which may
    hold its extracted cover) is removed."""
    planned: dict[ItemIdentity, str] = {}
    for output in outputs:
        try:
            plan = plan_adoption(library_root, output, index, adoption)
        except Exception as e:
            echo(f"SKIP {output.name}: {e}")
            continue
        # Two runs of one book (a full run and a --chapters run, say) would
        # publish over each other; adopt the first and name the conflict.
        if plan.identity in planned:
            echo(
                f"SKIP {output.name}: same book as {planned[plan.identity]}; "
                "adopt one of them (move the other out of the output folder)."
            )
            continue
        planned[plan.identity] = output.name
        plans.append(plan)
        echo(format_plan(plan))
        if apply:
            try:
                item = apply_adoption(library_root, plan)
                echo(f"  done:   {item}")
            except Exception as e:
                echo(f"  FAILED: {e} (old files kept)")
