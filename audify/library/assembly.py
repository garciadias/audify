"""Part assembly: ordered audio into one M4B, or into ordered Parts.

A book is one M4B while it fits inside ``max_part_hours``, and is cut at
track boundaries into ordered Parts when it does not. Every Part carries the
book's tags and a track number ``n/N``, so a server plays the Parts of one
book in order (CONTEXT.md, "Part").

The caller hands over the ordered audio together with the title each piece
narrates. Nothing here derives a title from a file name: deriving it in two
places is what made a book's embedded chapters disagree with the chapter
list in its ``metadata.json``.

Everything is written inside the caller's Work directory (ADR-0003).
Publishing a Library item is the caller's next step, not part of assembly,
so this module knows nothing about the Library root.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Protocol, Sequence

from audify.library.publish import ChapterMark
from audify.utils.audio import AudioProcessor
from audify.utils.constants import MAX_PART_HOURS
from audify.utils.m4b_builder import (
    append_chapter_metadata,
    assemble_m4b,
    write_metadata_header,
)

logger = logging.getLogger(__name__)

# The chapter file of a whole book stays next to its M4B: verify.py reads it
# when ffprobe is unavailable. A Part's chapter file is a working file.
WHOLE_BOOK_METADATA = "chapters.txt"

# Audio density. One bitrate for a book that fits in one file and for every
# Part of a longer book, so a book's quality does not depend on its length.
M4B_BITRATE = "64k"


class PartTags(Protocol):
    """The book's global M4B tags, given a Part's place in the book.

    ``BookMetadata.m4b_tags`` is the adapter for a book; audio that is not a
    book (a directory of files, voice samples) uses :func:`order_tags`.
    """

    def __call__(
        self, track: Optional[int] = None, total_tracks: Optional[int] = None
    ) -> Mapping[str, str]: ...


def order_tags(
    track: Optional[int] = None, total_tracks: Optional[int] = None
) -> Mapping[str, str]:
    """Only a Part's place in the sequence, for audio with no metadata.

    A file with no title and no author still has to be played in order, so a
    Part states its track number even when nothing else is known about it.
    """
    if track is None:
        return {}
    return {"track": f"{track}/{total_tracks}" if total_tracks else str(track)}


def folder_tags(name: str) -> PartTags:
    """Tags for audio assembled from a folder of files, named after it.

    A folder of articles is not a book: it has no Book metadata to ask, and
    *name* (the folder's own name) is everything that is known about it. It
    becomes the title and the artist, which is what a player groups by, and
    each Part keeps its place in the sequence, so the output is playable in
    order instead of arriving as untitled, unordered files.
    """

    def tags(
        track: Optional[int] = None, total_tracks: Optional[int] = None
    ) -> Mapping[str, str]:
        if not name:
            return order_tags(track, total_tracks)
        return {
            "title": name,
            "album": name,
            "artist": name,
            "album_artist": name,
            **order_tags(track, total_tracks),
        }

    return tags


@dataclass(frozen=True)
class Track:
    """One piece of audio and the title of the chapter it narrates."""

    audio: Path
    title: str


@dataclass(frozen=True)
class AssemblyRequest:
    """Everything assembly needs to know, and nothing more.

    Args:
        tracks: the audio in playback order, each with its title.
        work_dir: the Work directory; every file is written inside it.
        name: the base name of the output, without a suffix.
        tags: the book's global tags, asked once per Part.
        cover: the image to attach, when there is one.
        max_part_hours: how long one file may be before the book is cut.
        bitrate: encoding density of the audio, every Part included.
    """

    tracks: Sequence[Track]
    work_dir: Path
    name: str
    tags: PartTags = field(default=order_tags)
    cover: Optional[Path] = None
    max_part_hours: float = MAX_PART_HOURS
    bitrate: str = M4B_BITRATE


@dataclass(frozen=True)
class AssembledAudio:
    """What one assembly produced.

    Args:
        parts: the book's M4B files in playback order, and empty when the
            book is incomplete, because the Library root only ever receives
            complete items.
        chapters: the book's one continuous chapter list, with offsets that
            run across every Part.
        written: every M4B that assembled, whether or not the book is
            complete, so a caller can report what is on disk.
        failures: one line per Part that did not assemble.
    """

    parts: tuple[Path, ...]
    chapters: tuple[ChapterMark, ...]
    written: tuple[Path, ...]
    failures: tuple[str, ...] = ()


def _numbered_episodes(
    episodes_path: Optional[Path],
) -> list[tuple[Path, Optional[int]]]:
    """Each ``episode_*.mp3`` in name order, with the number it carries.

    The number is None for a file whose name holds none. One parser, so the
    tracks and the gaps between them always agree about what is on disk.
    """
    if episodes_path is None:
        return []
    found: list[tuple[Path, Optional[int]]] = []
    for mp3_file in sorted(Path(episodes_path).glob("episode_*.mp3")):
        try:
            found.append((mp3_file, int(mp3_file.stem.split("_")[1])))
        except (IndexError, ValueError):
            found.append((mp3_file, None))
    return found


def missing_episode_numbers(episodes_path: Optional[Path]) -> tuple[int, ...]:
    """The Episode numbers with no file, between the first and the last one.

    A run whose Episode 2 failed leaves a gap. Only numbers inside the range
    on disk are counted, so a run of part of a book (``--chapters 3-5``) that
    produced 3, 4 and 5 has no gap, while one that produced 3 and 5 is
    missing Episode 4.
    """
    numbers = {
        number for _, number in _numbered_episodes(episodes_path) if number is not None
    }
    if not numbers:
        return ()
    return tuple(sorted(set(range(min(numbers), max(numbers) + 1)) - numbers))


def episode_tracks(
    episodes_path: Optional[Path], chapter_titles: Sequence[str]
) -> list[Track]:
    """The Episodes on disk in order, each with the chapter it narrates.

    The number in the file name says which chapter an Episode narrates, so a
    run whose Episode 2 failed still names chapter three correctly; the
    position among the files on disk would name it after chapter two.
    """
    tracks: list[Track] = []
    for position, (mp3_file, number) in enumerate(
        _numbered_episodes(episodes_path), start=1
    ):
        if number is None:
            # Its audio still belongs in the book, so title it by position.
            logger.warning(
                f"{mp3_file.name} carries no episode number; "
                f"using its position ({position}) instead."
            )
            number = position
        title = (
            chapter_titles[number - 1] if 0 < number <= len(chapter_titles) else None
        ) or f"Episode {number}"
        tracks.append(Track(mp3_file, title))
    return tracks


def chapter_marks(
    tracks: Sequence[Track], durations: Optional[Sequence[float]] = None
) -> tuple[ChapterMark, ...]:
    """The book's one continuous chapter list, in seconds from its start.

    Parts are cut at track boundaries in playback order, so the cumulative
    track durations are also the offsets within the whole book, whichever
    Part a track ended up in. A track with no readable duration carries no
    audio and so gets no chapter.
    """
    tracks = tuple(tracks)
    if durations is None:
        durations = _durations(tracks)
    marks: list[ChapterMark] = []
    start = 0.0
    for item, duration in zip(tracks, durations):
        if duration <= 0:
            continue
        marks.append(ChapterMark(item.title, start, start + duration))
        start += duration
    return tuple(marks)


def assemble_audio(request: AssemblyRequest) -> AssembledAudio:
    """Turn the request's tracks into one M4B, or into ordered Parts.

    A Part that FFmpeg refuses is logged and recorded in ``failures``, which
    leaves the book incomplete; a whole book that FFmpeg refuses raises,
    which is what every caller does today.

    Raises:
        ValueError: when the request has no tracks, or names audio that is
            not on disk.
        subprocess.CalledProcessError: when FFmpeg fails on a whole book.
        FileNotFoundError: when FFmpeg is not installed.
    """
    tracks = tuple(request.tracks)
    if not tracks:
        raise ValueError("Assembling an M4B needs at least one track")
    missing = [str(item.audio) for item in tracks if not item.audio.exists()]
    if missing:
        raise ValueError(f"No audio to assemble at: {', '.join(missing)}")

    durations = _durations(tracks)
    total_hours = sum(durations) / 3600
    logger.info(f"Total audiobook duration: {total_hours:.2f} hours")
    chapters = chapter_marks(tracks, durations)

    # M4B/MP4 with AAC can technically hold well over a hundred hours, but
    # ~15h is the practical ceiling across common audiobook players, so the
    # default limit leaves a small safety margin.
    if total_hours <= request.max_part_hours:
        return _assemble_whole_book(request, tracks, durations, chapters)
    logger.info(
        f"Duration ({total_hours:.2f}h) exceeds {request.max_part_hours:.2f}h, "
        f"splitting into Parts for player compatibility"
    )
    return _assemble_parts(request, tracks, durations, chapters)


def _durations(tracks: Sequence[Track]) -> list[float]:
    """Each track's length in seconds, 0.0 for audio that cannot be read."""
    return [AudioProcessor.get_duration(str(item.audio)) for item in tracks]


def _plan_parts(
    durations: Sequence[float], max_part_hours: float
) -> list[list[int]]:
    """Group track positions into Parts, cutting before a Part overflows.

    A single track longer than the limit still gets a Part of its own: a
    track is never split, because a chapter is the unit a listener resumes.
    """
    limit = max_part_hours * 3600
    parts: list[list[int]] = []
    current: list[int] = []
    current_duration = 0.0
    for index, duration in enumerate(durations):
        if current and current_duration + duration > limit:
            parts.append(current)
            current = [index]
            current_duration = duration
        else:
            current.append(index)
            current_duration += duration
    if current:
        parts.append(current)
    return parts


def _write_metadata(
    metadata_path: Path,
    tags: Mapping[str, str],
    tracks: Sequence[Track],
    durations: Sequence[float],
) -> None:
    """Write the FFmpeg metadata file: the global tags, then the chapters.

    The tags must precede every ``[CHAPTER]`` section, which is why the
    header writer takes them.
    """
    write_metadata_header(metadata_path, tags)
    start_ms = 0
    for item, duration in zip(tracks, durations):
        if duration <= 0:
            logger.warning(
                f"No readable duration for {item.audio.name}; "
                f"it gets no chapter mark"
            )
            continue
        start_ms = append_chapter_metadata(
            metadata_path, item.title, start_ms, duration
        )


def _combine(
    tracks: Sequence[Track], temp: Path, bitrate: str, description: str
) -> None:
    """Concatenate *tracks* into *temp*, replacing whatever is there.

    A temporary M4B left behind by an earlier run was encoded from that
    run's track list, and nothing in the file says which one: reusing it
    ships audio these tracks never produced. So it is deleted first and
    every run re-encodes, however long that takes. A failed export leaves
    no half file behind either.
    """
    temp.unlink(missing_ok=True)
    logger.info(f"Combining {len(tracks)} audio files into {temp.name}...")
    try:
        AudioProcessor.combine_audio_files(
            [item.audio for item in tracks],
            temp,
            output_format="mp4",
            bitrate=bitrate,
            description=description,
        )
    except Exception:
        # pydub reports a refused export as CouldntEncodeError, not OSError.
        temp.unlink(missing_ok=True)
        raise


def _assemble_whole_book(
    request: AssemblyRequest,
    tracks: Sequence[Track],
    durations: Sequence[float],
    chapters: tuple[ChapterMark, ...],
) -> AssembledAudio:
    """One M4B for the whole book, with its chapters and its tags."""
    final = request.work_dir / f"{request.name}.m4b"
    temp = request.work_dir / f"{request.name}.tmp.m4b"
    metadata_path = request.work_dir / WHOLE_BOOK_METADATA
    logger.info(f"Creating a single M4B: {final}")

    _write_metadata(metadata_path, request.tags(), tracks, durations)

    try:
        _combine(tracks, temp, request.bitrate, "Combining Episodes")
    except ValueError as e:
        logger.error(f"Cannot create the M4B: {e}")
        # An M4B left by an earlier run is not this run's output, so it is
        # not offered for publishing: it can be older than the Episodes.
        return AssembledAudio(
            parts=(), chapters=chapters, written=(), failures=(str(e),)
        )

    logger.info("Adding metadata and cover image using FFmpeg...")
    try:
        assemble_m4b(temp, metadata_path, final, request.cover)
    finally:
        # Whether or not FFmpeg accepted it, the temporary file has served
        # its purpose; a retry encodes the Episodes it finds then.
        temp.unlink(missing_ok=True)
    logger.info(f"M4B audiobook created: {final}")
    produced = (final,) if final.exists() else ()
    return AssembledAudio(parts=produced, chapters=chapters, written=produced)


def _assemble_parts(
    request: AssemblyRequest,
    tracks: Sequence[Track],
    durations: Sequence[float],
    chapters: tuple[ChapterMark, ...],
) -> AssembledAudio:
    """One M4B per Part, each tagged with its place in the book."""
    groups = _plan_parts(durations, request.max_part_hours)
    total = len(groups)
    logger.info(f"Split into {total} parts")
    built: list[Path] = []
    failures: list[str] = []

    for number, group in enumerate(groups, start=1):
        part_tracks = [tracks[index] for index in group]
        part_durations = [durations[index] for index in group]
        logger.info(
            f"Processing part {number}/{total} ({len(part_tracks)} tracks, "
            f"{sum(part_durations) / 3600:.2f}h)"
        )
        temp = request.work_dir / f"{request.name}_part{number}.tmp.m4b"
        final = request.work_dir / f"{request.name}_part{number}.m4b"
        metadata_path = request.work_dir / f"chapters_part{number}.txt"

        try:
            _combine(part_tracks, temp, request.bitrate, f"Combining Part {number}")
        except ValueError as e:
            logger.error(f"Cannot create part {number}: {e}")
            failures.append(f"Part {number}: {e}")
            continue
        if not temp.exists():
            logger.error(f"Failed to create the temporary M4B for part {number}")
            failures.append(f"Part {number}: no temporary M4B was created")
            continue

        _write_metadata(
            metadata_path,
            request.tags(track=number, total_tracks=total),
            part_tracks,
            part_durations,
        )
        logger.info(f"Creating final M4B for part {number}: {final}")
        try:
            assemble_m4b(temp, metadata_path, final, request.cover)
        except (subprocess.CalledProcessError, OSError) as e:
            logger.error(f"M4B creation failed for part {number}: {e}")
            failures.append(f"Part {number}: {e}")
            continue
        finally:
            temp.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        built.append(final)

    logger.info(f"Created {len(built)} of {total} M4B files for a long audiobook")
    # The Library root only ever receives complete items, so a book with a
    # missing Part has no Parts to publish at all.
    complete = len(built) == total
    return AssembledAudio(
        parts=tuple(built) if complete else (),
        chapters=chapters,
        written=tuple(built),
        failures=tuple(failures),
    )
