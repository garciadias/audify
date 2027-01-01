"""Publish a Library item: one self-contained folder per book.

A Library item is assembled under a hidden (dot-prefixed) name inside the
Library root, then renamed into place, so the audiobook server never scans a
half-built book (ADR-0003). See CONTEXT.md, "Library delivery".
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from audify.library.identity import ItemIdentity, item_identity
from audify.library.metadata import BookMetadata
from audify.library.rendition import Rendition
from audify.utils.chapter_selection import folder_selection, same_selection
from audify.utils.file_utils import MAX_FILESYSTEM_NAME_BYTES

logger = logging.getLogger(__name__)

LIBRARY_ROOT_ENV = "AUDIFY_LIBRARY_ROOT"
UNKNOWN_AUTHOR = "Unknown Author"
UNTITLED = "Untitled"
METADATA_JSON = "metadata.json"
COVER_NAME = "cover.jpg"
MANIFEST = ".audify.json"
MANIFEST_VERSION = 1
# The Episode numbers a published book has no audio for. The key is absent
# from a complete item, and a reader that does not know it reads the item as
# complete, so the manifest version does not change.
MISSING_EPISODES = "missing_episodes"
_TMP_PREFIX = ".audify-publishing-"

# Characters that are invalid on Windows or FAT/exFAT SD cards (the library is
# synced to an Android phone), plus control characters.
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass(frozen=True)
class ChapterMark:
    """One chapter of the whole book, in seconds from the start."""

    title: str
    start: float
    end: float


def safe_name(name: str) -> str:
    """A folder or file name that is valid on Linux, Android and FAT media."""
    cleaned = _UNSAFE.sub(" ", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    encoded = cleaned.encode("utf-8")
    if len(encoded) > MAX_FILESYSTEM_NAME_BYTES:
        cleaned = encoded[:MAX_FILESYSTEM_NAME_BYTES].decode("utf-8", "ignore")
        cleaned = cleaned.strip(" .")
    return cleaned


def resolve_library_root(explicit: Optional[str | Path]) -> Optional[Path]:
    """The configured Library root: the explicit value, else the environment."""
    value = explicit or os.environ.get(LIBRARY_ROOT_ENV)
    return Path(value).expanduser().resolve() if value else None


def check_separate(library_root: Path, work_dir: Path) -> None:
    """Refuse a Library root that is, contains, or sits inside the Work directory.

    Raises:
        ValueError: When the two directories overlap (ADR-0003).
    """
    root = library_root.resolve()
    work = work_dir.resolve()
    if root == work or root in work.parents or work in root.parents:
        raise ValueError(
            f"Library root {root} overlaps the work directory {work}; "
            "they must be separate folders (see ADR-0003)."
        )


def item_title(
    metadata: BookMetadata,
    folder_title: Optional[str] = None,
    source_ebook: Optional[Path] = None,
) -> str:
    """The name a Library item's folder and files take, never empty.

    A title the Metadata override cleared on purpose stays cleared (an
    override wins over every source, and resolution does not refill it), so
    such an item is named after its Source ebook's file instead, and after
    ``Untitled`` when there is no ebook either. The rendition's own suffix is
    kept, so a Translated rendition of a titleless book still gets a folder
    of its own (``the_wandering_earth [pt]``).

    *folder_title* replaces the title, for a Translated rendition or a
    Derived work whose title field stays the book's.
    """
    if metadata.title.strip():
        return safe_name(folder_title or metadata.title) or UNTITLED
    stand_in = (safe_name(source_ebook.stem) if source_ebook else "") or UNTITLED
    suffix = (folder_title or "").strip()
    return safe_name(f"{stand_in} {suffix}".strip())


def item_relative_dir(
    metadata: BookMetadata,
    folder_title: Optional[str] = None,
    source_ebook: Optional[Path] = None,
) -> Path:
    """``Author/[Series/]Title`` for a Library item.

    *folder_title* replaces the title in the last folder name, for a
    Translated rendition (``Title [pt]``) whose title stays the ebook's.
    *source_ebook* names an item whose title was cleared (:func:`item_title`).
    """
    author = safe_name(metadata.authors[0]) if metadata.authors else ""
    parts = [author or UNKNOWN_AUTHOR]
    if metadata.series:
        series = safe_name(metadata.series[0].name)
        if series:
            parts.append(series)
    parts.append(item_title(metadata, folder_title, source_ebook))
    return Path(*parts)


def audio_names(
    metadata: BookMetadata,
    audio_files: Sequence[Path],
    source_ebook: Optional[Path] = None,
) -> list[str]:
    """File names for the audio inside a Library item.

    One file is ``Title.m4b``; Parts are ``Title - Part 01.m4b`` and so on, so
    the order is right even for a player that ignores track tags.
    """
    title = item_title(metadata, source_ebook=source_ebook)
    if len(audio_files) == 1:
        return [f"{title}{audio_files[0].suffix}"]
    width = max(2, len(str(len(audio_files))))
    return [
        f"{title} - Part {i:0{width}d}{audio.suffix}"
        for i, audio in enumerate(audio_files, start=1)
    ]


def ebook_name(metadata: BookMetadata, source_ebook: Path) -> str:
    """File name of the Source ebook inside a Library item: ``Title.epub``.

    Downloads arrive named like ``Title{Author}(2026, Publisher){id}
    libgen.li.epub``; the server lists that name as the ebook's.
    """
    return (
        f"{item_title(metadata, source_ebook=source_ebook)}"
        f"{source_ebook.suffix.lower()}"
    )


def abs_metadata(
    metadata: BookMetadata, chapters: Optional[Sequence[ChapterMark]] = None
) -> dict[str, Any]:
    """Audiobookshelf ``metadata.json`` content for *metadata*.

    Only keys Audiobookshelf accepts are written. ``chapters`` is included only
    when given, because an empty list would erase the chapters read from the
    audio files.
    """
    data: dict[str, Any] = {
        "tags": list(metadata.tags),
        "title": metadata.title or None,
        "subtitle": metadata.subtitle or None,
        "authors": list(metadata.authors),
        "narrators": list(metadata.narrators),
        "series": [entry.label() for entry in metadata.series],
        "genres": list(metadata.genres),
        "publishedYear": metadata.published_year or None,
        "publishedDate": metadata.published_date or None,
        "publisher": metadata.publisher or None,
        "description": metadata.description or None,
        "isbn": metadata.isbn or None,
        "asin": None,
        "language": metadata.language or None,
        "explicit": False,
        "abridged": False,
    }
    if chapters:
        data["chapters"] = [
            {
                "id": i,
                "start": round(c.start, 3),
                "end": round(c.end, 3),
                "title": c.title,
            }
            for i, c in enumerate(chapters)
        ]
    return data


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _planned_files(
    metadata: BookMetadata,
    audio_files: Sequence[Path],
    source_ebook: Optional[Path],
    cover: Optional[Path],
    chapters: Optional[Sequence[ChapterMark]],
) -> dict[str, Path | bytes]:
    """Every file Audify writes into a Library item: name to source or content."""
    planned: dict[str, Path | bytes] = dict(
        zip(audio_names(metadata, audio_files, source_ebook), audio_files)
    )
    if source_ebook is not None:
        planned[ebook_name(metadata, source_ebook)] = source_ebook
    if cover is not None and cover.exists():
        planned[COVER_NAME] = cover
    planned[METADATA_JSON] = (
        json.dumps(abs_metadata(metadata, chapters), indent=2, ensure_ascii=False)
        + "\n"
    ).encode("utf-8")
    return planned


def _write(dest: Path, source: Path | bytes) -> None:
    """Write *dest* atomically: a hidden temporary sibling, then a rename."""
    tmp = dest.with_name(f".{dest.name}.audify-tmp")
    try:
        if isinstance(source, bytes):
            tmp.write_bytes(source)
        else:
            shutil.copy2(source, tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


class SelectionConflict(FileExistsError):
    """The Library item was made from other chapters than this run."""


def describe_selection(selection: Optional[str]) -> str:
    return f"chapters {selection}" if selection else "the whole book"


def read_manifest(item_dir: Path) -> Optional[dict[str, Any]]:
    """The Item manifest of *item_dir*, or None when it has none."""
    path = item_dir / MANIFEST
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Unreadable item manifest {path}: {e}")
        return None
    return data if isinstance(data, dict) else None


def _write_manifest(
    item_dir: Path, plan: PublishPlan, files: dict[str, str]
) -> None:
    """Write the Item manifest: what *plan* decided, plus the file hashes.

    Everything recorded is read off the plan, so the manifest describes the
    publish that just happened rather than a second set of arguments.
    """
    request = plan.request
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "identity": plan.identity.to_json() if plan.identity else None,
        "folder": plan.folder,
        # The chapters the item was made from (None: the whole book).
        "selection": request.selection,
        "ebook": plan.ebook,
        "files": dict(sorted(files.items())),
    }
    missing = sorted(request.missing_episodes)
    if missing:
        # Only an incomplete item carries the key, so a complete re-publish
        # of a book clears the mark by not writing it again.
        manifest[MISSING_EPISODES] = missing
    if request.manifest_extra:
        manifest.update(request.manifest_extra)
    _write(
        item_dir / MANIFEST,
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )


def item_missing_episodes(item_dir: Path) -> tuple[int, ...]:
    """The Episode numbers the Library item in *item_dir* records as missing.

    Empty for a complete item, and for one published before the field
    existed: an item that says nothing about its Episodes is read as whole.
    """
    recorded = (read_manifest(item_dir) or {}).get(MISSING_EPISODES)
    if recorded is None:
        return ()
    if not isinstance(recorded, list):
        logger.warning(f"{item_dir}: {MISSING_EPISODES} is not a list; ignoring it.")
        return ()
    return tuple(sorted(n for n in recorded if isinstance(n, int)))


def describe_missing_episodes(missing: Sequence[int]) -> str:
    """``Episode 2 is missing`` or ``Episodes 2, 5 are missing``."""
    numbers = ", ".join(str(number) for number in missing)
    if len(missing) == 1:
        return f"Episode {numbers} is missing"
    return f"Episodes {numbers} are missing"


def find_library_item(library_root: Path, identity: ItemIdentity) -> Optional[Path]:
    """The existing Library item with *identity*, found through its manifest.

    Only an identity equal to the one the manifest records matches. Runs made
    with ``--translate en`` on an ``en`` book once recorded "en" as the
    identity language where a run now records none; such an item is no longer
    recognised, so re-publishing that book creates a second item (see the
    README, "Publishing to an audiobook library", for how to correct such a
    manifest by hand).
    """
    if not library_root.is_dir():
        return None
    for manifest_path in library_root.rglob(MANIFEST):
        item_dir = manifest_path.parent
        if any(
            part.startswith(".") for part in item_dir.relative_to(library_root).parts
        ):
            continue  # a staging folder, or hidden by the user
        manifest = read_manifest(item_dir)
        if not manifest or not manifest.get("identity"):
            continue
        if ItemIdentity.from_json(manifest["identity"]) == identity:
            return item_dir
    return None


def selection_refusal(
    library_root: Path,
    item_dir: Path,
    selection: Optional[str],
    replace: bool = False,
) -> Optional[str]:
    """Why *selection* may not Re-publish *item_dir*, or None when it may.

    A ``--chapters 3-5`` run of a book has the book's Item identity, so
    without this it would replace the full audiobook. An item published
    before selections were recorded is updated, with a warning.
    """
    manifest = read_manifest(item_dir) or {}
    if "selection" in manifest:
        recorded = manifest["selection"]
    elif manifest.get("adopted_from"):
        # Adopted before selections were recorded: the old work folder's
        # name carries the selection (<book>_chapters_<sel>, or none).
        recorded = folder_selection(Path(manifest["adopted_from"][0]).parent.name)
    else:
        logger.warning(
            f"{item_dir}: the item records no chapter selection, so it cannot "
            f"be checked; updating it with {describe_selection(selection)}. "
            "Re-run it once with its original --chapters to record them."
        )
        return None
    if not same_selection(recorded, selection) and not replace:
        return (
            f"Library item {item_dir.relative_to(library_root)} holds "
            f"{describe_selection(recorded)}; this run is "
            f"{describe_selection(selection)}"
        )
    return None


def retained_ebook_name(item_dir: Path, planned_name: str) -> str:
    """The ebook file name a Re-publish of *item_dir* writes.

    An item keeps the ebook name it already has, so a second copy under the
    new title-based name never gives the folder two ebooks. Without a
    recorded ebook, or when that file is gone, the planned name is used.
    """
    old = (read_manifest(item_dir) or {}).get("ebook")
    if old and old != planned_name and (item_dir / old).exists():
        return str(old)
    return planned_name


class PublishAction(Enum):
    """What publishing this request does to the Library root."""

    CREATE = "create"
    REPUBLISH = "republish"
    REFUSE = "refuse"


class KeepReason(Enum):
    """Why a file inside an existing Library item is not written again."""

    NOT_AUDIFY = "not written by Audify"
    HAND_EDITED = "edited by hand since last publish"
    SOURCE_EBOOK = "the Source ebook is never replaced"


@dataclass(frozen=True)
class KeptFile:
    """A planned file an existing Library item keeps as it is.

    *recorded* is the hash the Item manifest keeps for it; without one the
    file is dropped from the manifest, which makes it the user's from then on.
    """

    reason: KeepReason
    recorded: Optional[str] = None


@dataclass(frozen=True)
class PublishRequest:
    """Everything Publish needs to know about one finished run.

    Attributes:
        library_root: The folder the audiobook server scans.
        rendition: Book metadata adjusted for this rendition, the folder
            title, whether the Source ebook belongs inside, the task and the
            translation target.
        audio: The M4B, or every Part of the book in order.
        book_key: The book's identity across runs, None when it could not be
            computed (such a run can only create a new Library item).
        chapters: The whole-book chapter list for metadata.json.
        source_ebook: The EPUB or PDF the run was made from. It is copied in
            only for a rendition that includes the ebook.
        cover: Cover image, copied in as ``cover.jpg``.
        selection: The chapters this run narrated (``selection_label``), None
            for the whole book.
        replace_item: Re-publish over an item made from other chapters.
        missing_episodes: The Episode numbers the run produced no audio for.
            A book with a gap is still assembled and published; the numbers
            are what marks its Library item incomplete.
        manifest_extra: Extra keys for the Item manifest (provenance, ...).
    """

    library_root: Path
    rendition: Rendition
    audio: Sequence[Path]
    book_key: Optional[str] = None
    chapters: Sequence[ChapterMark] = ()
    source_ebook: Optional[Path] = None
    cover: Optional[Path] = None
    selection: Optional[str] = None
    replace_item: bool = False
    missing_episodes: Sequence[int] = ()
    manifest_extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def metadata(self) -> BookMetadata:
        return self.rendition.metadata

    @property
    def ebook(self) -> Optional[Path]:
        """The Source ebook that belongs inside the item, if any.

        A Derived work holds no ebook, so the rendition decides this and the
        caller does not have to.
        """
        return self.source_ebook if self.rendition.include_ebook else None


@dataclass(frozen=True)
class PublishPlan:
    """What publishing *request* will do, decided before anything is written.

    The plan is what `apply_publish` executes, so a dry run prints exactly
    what a later apply does; nothing is decided twice.

    Attributes:
        identity: The Item identity this run records.
        action: Create a Library item, Re-publish one, or refuse.
        target: The item folder, relative to the Library root.
        existing: The item being Re-published, None when creating one.
        folder: The folder the Item manifest records (fixed at first Publish,
            except for a Translated item whose folder is renamed).
        renamed_from: The item's current folder, when this Re-publish moves
            it to *target*; None when the folder stays as it is.
        ebook: The Source ebook's name inside the item, None without one.
        writes: Name to source path or content, for every file written.
        keeps: Name to why the existing item keeps its own file.
        deletes: Names removed because they are no longer part of the book.
        refusal: Why nothing is published, when the action is refuse.
    """

    request: PublishRequest
    identity: Optional[ItemIdentity]
    action: PublishAction
    target: Path
    existing: Optional[Path] = None
    folder: str = ""
    renamed_from: Optional[Path] = None
    ebook: Optional[str] = None
    writes: Mapping[str, Path | bytes] = field(default_factory=dict)
    keeps: Mapping[str, KeptFile] = field(default_factory=dict)
    deletes: Sequence[str] = ()
    refusal: Optional[str] = None

    def describe(self, indent: str = "") -> str:
        """The plan as text, for a dry run or a log line."""
        if self.action is PublishAction.REFUSE:
            return f"{indent}refused: {self.refusal}"
        lines = [f"{indent}target: {self.target}/"]
        if self.renamed_from is not None:
            lines.append(f"{indent}  rename: {self.renamed_from}/")
        lines += [f"{indent}  {name}" for name in self.writes]
        lines += [
            f"{indent}  keep: {name} ({kept.reason.value})"
            for name, kept in self.keeps.items()
        ]
        lines += [f"{indent}  delete: {name}" for name in self.deletes]
        return "\n".join(lines)


def _translated_rename(request: PublishRequest, item_dir: Path) -> Optional[Path]:
    """The folder a Re-published Translated item moves to, or None to stay.

    A Translated item's folder carries its translated title, so a run that
    translates the title differently (the first one was made before the
    translation worked, or its wording was corrected in the cache) would
    otherwise leave a folder that disagrees with the audio and the metadata
    inside it. The folder of every other rendition is fixed at first Publish.
    """
    if not request.rendition.translation_target:
        return None
    current = item_dir.relative_to(request.library_root)
    wanted = item_relative_dir(request.metadata, request.rendition.folder_title)
    if wanted == current:
        return None
    if (request.library_root / wanted).exists():
        logger.warning(
            f"Keeping the Library item folder {current}: it no longer matches "
            f"the book, and {wanted} already exists."
        )
        return None
    return wanted


def _republish_plan(
    request: PublishRequest,
    identity: Optional[ItemIdentity],
    item_dir: Path,
    planned: dict[str, Path | bytes],
    ebook: Optional[str],
) -> PublishPlan:
    """Plan an update of the existing item *item_dir*, keeping its folder.

    A file whose hash differs from what Audify last wrote was edited by hand:
    it is kept and dropped from the manifest, so it stays the user's from then
    on. Files Audify never wrote are untouched. The Source ebook is never
    replaced or deleted. A file Audify wrote and no longer plans is removed,
    unless it too was edited by hand.
    """
    library_root = request.library_root
    manifest = read_manifest(item_dir) or {}
    recorded: dict[str, str] = dict(manifest.get("files") or {})
    old_ebook = manifest.get("ebook")
    if ebook:
        kept_name = retained_ebook_name(item_dir, ebook)
        planned = {(kept_name if k == ebook else k): v for k, v in planned.items()}
        ebook = kept_name

    writes: dict[str, Path | bytes] = {}
    keeps: dict[str, KeptFile] = {}
    for name, source in planned.items():
        dest = item_dir / name
        if dest.exists():
            if name not in recorded:
                keeps[name] = KeptFile(KeepReason.NOT_AUDIFY)
                continue
            if _sha256(dest) != recorded[name]:
                keeps[name] = KeptFile(KeepReason.HAND_EDITED)
                continue
            if name in (ebook, old_ebook):
                keeps[name] = KeptFile(KeepReason.SOURCE_EBOOK, recorded[name])
                continue
        writes[name] = source

    deletes = [
        name
        for name, digest in recorded.items()
        if name not in planned
        and name not in (ebook, old_ebook)
        and (item_dir / name).exists()
        and _sha256(item_dir / name) == digest
    ]
    current = item_dir.relative_to(library_root)
    renamed_to = _translated_rename(request, item_dir)
    # A renamed item records where it went; every other item records the
    # folder fixed at first Publish, which its owner may have moved by hand.
    folder = (
        renamed_to.as_posix()
        if renamed_to
        else manifest.get("folder") or current.as_posix()
    )
    return PublishPlan(
        request=request,
        identity=identity,
        action=PublishAction.REPUBLISH,
        target=renamed_to or current,
        existing=item_dir,
        folder=folder,
        renamed_from=current if renamed_to else None,
        ebook=ebook or old_ebook,
        writes=writes,
        keeps=keeps,
        deletes=deletes,
    )


def plan_publish(request: PublishRequest) -> PublishPlan:
    """Decide where *request* is published, whether it may be, and what changes.

    Nothing is written. The Library root is read, so a plan can go stale if
    the library changes between planning and applying.

    Raises:
        ValueError: When there is no audio to publish.
    """
    if not request.audio:
        raise ValueError("No audio files to publish.")
    metadata = request.metadata
    source_ebook = request.ebook
    planned = _planned_files(
        metadata, request.audio, source_ebook, request.cover, request.chapters
    )
    ebook = ebook_name(metadata, source_ebook) if source_ebook is not None else None
    identity = item_identity(request.book_key, request.rendition)

    if identity is not None:
        existing = find_library_item(request.library_root, identity)
        if existing is not None:
            refusal = selection_refusal(
                request.library_root, existing, request.selection, request.replace_item
            )
            if refusal is not None:
                return PublishPlan(
                    request=request,
                    identity=identity,
                    action=PublishAction.REFUSE,
                    target=existing.relative_to(request.library_root),
                    existing=existing,
                    refusal=refusal,
                )
            return _republish_plan(request, identity, existing, planned, ebook)

    target = item_relative_dir(metadata, request.rendition.folder_title, source_ebook)
    final_dir = request.library_root / target
    if final_dir.exists():
        return PublishPlan(
            request=request,
            identity=identity,
            action=PublishAction.REFUSE,
            target=target,
            refusal=f"Library item already exists: {final_dir}",
        )
    return PublishPlan(
        request=request,
        identity=identity,
        action=PublishAction.CREATE,
        target=target,
        folder=target.as_posix(),
        ebook=ebook,
        writes=planned,
    )


def _refusal(plan: PublishPlan) -> FileExistsError:
    """The error a refusing plan raises when it is applied anyway.

    A refusal over an existing item is a selection conflict; one without is a
    folder that is not this book's Library item.
    """
    message = plan.refusal or "Nothing to publish."
    if plan.existing is not None:
        return SelectionConflict(message)
    return FileExistsError(message)


def apply_publish(plan: PublishPlan) -> Path:
    """Carry out *plan* and return the Library item folder.

    Raises:
        FileExistsError: When the plan refuses (`SelectionConflict` for a
            Library item made from other chapters).
    """
    if plan.action is PublishAction.REFUSE:
        raise _refusal(plan)
    request = plan.request
    request.library_root.mkdir(parents=True, exist_ok=True)
    if plan.existing is not None:
        return _apply_republish(plan, plan.existing)
    return _apply_create(plan)


def _rename_item_folder(plan: PublishPlan, item_dir: Path) -> Path:
    """Move *item_dir* to the folder *plan* chose, and return where it is.

    The move is one rename, so the item is never half way between two
    folders. A name taken since the plan was made (by another run, or by
    hand) is left alone and the item keeps the folder it has.
    """
    if plan.renamed_from is None:
        return item_dir
    destination = plan.request.library_root / plan.target
    if destination.exists():
        logger.warning(
            f"Not renaming {item_dir} to {destination}: that folder exists. "
            "The item keeps its folder; its files are updated as planned."
        )
        return item_dir
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.rename(item_dir, destination)
    logger.info(f"Renamed the Library item {item_dir} to {destination}.")
    _prune_empty_parents(item_dir.parent, plan.request.library_root)
    return destination


def _prune_empty_parents(folder: Path, library_root: Path) -> None:
    """Remove folders the moved item left empty, up to the Library root."""
    while folder != library_root and library_root in folder.parents:
        try:
            folder.rmdir()
        except OSError:
            return
        folder = folder.parent


def _apply_republish(plan: PublishPlan, item_dir: Path) -> Path:
    item_dir = _rename_item_folder(plan, item_dir)
    if plan.renamed_from is not None:
        # Where the item ended up is what its manifest has to record, also
        # when the rename was skipped.
        plan = replace(
            plan, folder=item_dir.relative_to(plan.request.library_root).as_posix()
        )
    written: dict[str, str] = {}
    for name, source in plan.writes.items():
        dest = item_dir / name
        _write(dest, source)
        written[name] = _sha256(dest)
    for name, kept in plan.keeps.items():
        if kept.recorded is not None:
            written[name] = kept.recorded
            continue
        message = f"Keeping {name}: {kept.reason.value}."
        if kept.reason is KeepReason.HAND_EDITED:
            logger.warning(message)
        else:
            logger.info(message)
    for name in plan.deletes:
        (item_dir / name).unlink(missing_ok=True)
        logger.info(f"Removed {name}: no longer part of this book.")
    _write_manifest(item_dir, plan, written)
    logger.info(f"Re-published Library item: {item_dir}")
    return item_dir


def _apply_create(plan: PublishPlan) -> Path:
    library_root = plan.request.library_root
    final_dir = library_root / plan.target
    staging = library_root / f"{_TMP_PREFIX}{uuid.uuid4().hex[:12]}"
    staging.mkdir()
    created_parents = [p for p in final_dir.parents if not p.exists()]
    try:
        written: dict[str, str] = {}
        for name, source in plan.writes.items():
            _write(staging / name, source)
            written[name] = _sha256(staging / name)
        # The manifest goes in before the rename, so the item never appears
        # in the library without it.
        _write_manifest(staging, plan, written)
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        os.rename(staging, final_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        # Remove Author/Series folders made for this item, deepest first, so a
        # failed publish leaves no empty folder for the server to list.
        for parent in sorted(created_parents, key=lambda p: len(p.parts), reverse=True):
            try:
                parent.rmdir()
            except OSError:
                pass
        raise
    logger.info(f"Published Library item: {final_dir}")
    return final_dir


def publish_item(request: PublishRequest) -> Path:
    """Publish *request* and return the Library item folder.

    Planning and applying in one call, for a caller that does not show the
    plan first.

    Raises:
        FileExistsError: When the target folder exists but is not this book's
            Library item (`SelectionConflict` when it is the item and this run
            narrated other chapters).
        ValueError: When there is no audio to publish.
    """
    return apply_publish(plan_publish(request))
