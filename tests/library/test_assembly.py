"""Tests for assembling ordered audio into one M4B, or into ordered Parts."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from audify.library.adopt import read_chapters
from audify.library.assembly import (
    AssemblyRequest,
    Track,
    _plan_parts,
    assemble_audio,
    chapter_marks,
    missing_episode_numbers,
)
from audify.utils.audio import AudioProcessor
from tests.fixtures.audio import aac_track, bit_rate, m4b_tags, silent_mp3, tone_mp3
from tests.fixtures.capabilities import needs_ffmpeg


def _book_tags(track=None, total_tracks=None) -> dict:
    """A book's global tags, the way BookMetadata.m4b_tags gives them."""
    tags = {"title": "A Book", "album": "A Book", "artist": "An Author"}
    if track is not None:
        tags["track"] = f"{track}/{total_tracks}" if total_tracks else str(track)
    return tags


def _tracks(tmp_path, *titled_durations) -> list:
    """One MP3 per (title, seconds) pair, in playback order."""
    audio = tmp_path / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    return [
        Track(silent_mp3(audio / f"track_{index:03d}.mp3", seconds), title)
        for index, (title, seconds) in enumerate(titled_durations, start=1)
    ]


def _audible_tracks(tmp_path, *titled_durations) -> list:
    """The same, with real sound in it, so the encoding density is readable."""
    audio = tmp_path / "audible"
    audio.mkdir(parents=True, exist_ok=True)
    return [
        Track(tone_mp3(audio / f"track_{index:03d}.mp3", seconds), title)
        for index, (title, seconds) in enumerate(titled_durations, start=1)
    ]


@needs_ffmpeg
def test_a_short_book_is_one_m4b_with_its_chapters_and_tags(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    request = AssemblyRequest(
        tracks=_tracks(tmp_path, ("Opening", 2), ("Ending", 2)),
        work_dir=work,
        name="a_book",
        tags=_book_tags,
    )

    assembled = assemble_audio(request)

    m4b = work / "a_book.m4b"
    assert assembled.parts == (m4b,)
    assert assembled.written == (m4b,)
    assert assembled.failures == ()
    assert [mark.title for mark in read_chapters(m4b)] == ["Opening", "Ending"]
    tags = m4b_tags(m4b)
    assert tags["title"] == "A Book"
    assert "track" not in tags
    assert (work / "chapters.txt").exists()
    assert not (work / "a_book.tmp.m4b").exists()


@needs_ffmpeg
def test_audio_that_is_not_a_book_still_states_its_order(tmp_path):
    """No title and no author, but a Part says which Part it is."""
    work = tmp_path / "work"
    work.mkdir()
    request = AssemblyRequest(
        tracks=_tracks(tmp_path, ("One", 2), ("Two", 2), ("Three", 2)),
        work_dir=work,
        name="samples",
        max_part_hours=5 / 3600,
    )

    assembled = assemble_audio(request)

    assert [m4b_tags(part)["track"] for part in assembled.parts] == ["1/2", "2/2"]
    assert all("title" not in m4b_tags(part) for part in assembled.parts)


@needs_ffmpeg
def test_a_long_book_becomes_ordered_parts(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    request = AssemblyRequest(
        tracks=_tracks(tmp_path, ("One", 2), ("Two", 2), ("Three", 2)),
        work_dir=work,
        name="a_book",
        tags=_book_tags,
        # Five seconds of Part: the first two tracks fit, the third does not.
        max_part_hours=5 / 3600,
    )

    assembled = assemble_audio(request)

    assert assembled.parts == (work / "a_book_part1.m4b", work / "a_book_part2.m4b")
    assert assembled.written == assembled.parts
    assert not (work / "a_book.m4b").exists()
    assert [m4b_tags(part)["track"] for part in assembled.parts] == ["1/2", "2/2"]
    assert all(m4b_tags(part)["title"] == "A Book" for part in assembled.parts)
    # Each Part's own marks start at the Part; the book's list does not.
    assert [m.title for m in read_chapters(assembled.parts[0])] == ["One", "Two"]
    assert [m.title for m in read_chapters(assembled.parts[1])] == ["Three"]
    assert read_chapters(assembled.parts[1])[0].start == 0.0
    assert [m.title for m in assembled.chapters] == ["One", "Two", "Three"]
    assert assembled.chapters[2].start == pytest.approx(
        assembled.chapters[1].end
    )
    assert not list(work.glob("chapters_part*.txt"))
    assert not list(work.glob("*.tmp.m4b"))


@needs_ffmpeg
def test_every_part_is_as_dense_as_a_book_that_fits_in_one_file(tmp_path):
    """A long book is not encoded more thinly than a short one."""
    tracks = _audible_tracks(tmp_path, ("One", 2), ("Two", 2), ("Three", 2))
    whole = tmp_path / "whole"
    whole.mkdir()
    split = tmp_path / "split"
    split.mkdir()

    one_file = assemble_audio(
        AssemblyRequest(tracks=tracks, work_dir=whole, name="a_book")
    )
    parts = assemble_audio(
        AssemblyRequest(
            tracks=tracks,
            work_dir=split,
            name="a_book",
            # Five seconds of Part: the first two tracks fit, the third does not.
            max_part_hours=5 / 3600,
        )
    )

    assert len(parts.parts) == 2
    reference = bit_rate(one_file.parts[0])
    assert [bit_rate(part) for part in parts.parts] == [
        pytest.approx(reference, rel=0.2),
        pytest.approx(reference, rel=0.2),
    ]


@needs_ffmpeg
def test_a_book_missing_a_part_has_no_parts_to_publish(tmp_path):
    """One Part FFmpeg refused leaves an incomplete book, not half a book."""
    work = tmp_path / "work"
    work.mkdir()
    request = AssemblyRequest(
        tracks=_tracks(tmp_path, ("One", 2), ("Two", 2), ("Three", 2)),
        work_dir=work,
        name="a_book",
        tags=_book_tags,
        max_part_hours=5 / 3600,
    )

    def refuse_the_second(temp, metadata, final, cover=None):
        if final.name.endswith("part2.m4b"):
            raise subprocess.CalledProcessError(1, "ffmpeg")
        final.write_bytes(b"an m4b")

    with patch("audify.library.assembly.assemble_m4b", refuse_the_second):
        assembled = assemble_audio(request)

    assert assembled.parts == ()
    assert assembled.written == (work / "a_book_part1.m4b",)
    assert len(assembled.failures) == 1
    assert "Part 2" in assembled.failures[0]
    # The Part that failed leaves no temporary file for a retry to reuse.
    assert not list(work.glob("*.tmp.m4b"))


@needs_ffmpeg
def test_a_stale_temporary_file_is_never_reused(tmp_path):
    """A temporary M4B of another track list must not ship as this book."""
    work = tmp_path / "work"
    work.mkdir()
    # One second of audio left by an earlier run, four seconds of tracks now.
    aac_track(work / "a_book.tmp.m4b", seconds=1)
    request = AssemblyRequest(
        tracks=_tracks(tmp_path, ("Opening", 2), ("Ending", 2)),
        work_dir=work,
        name="a_book",
        tags=_book_tags,
    )

    assembled = assemble_audio(request)

    m4b = assembled.parts[0]
    assert AudioProcessor.get_duration(str(m4b)) == pytest.approx(4, abs=0.3)
    assert [mark.title for mark in read_chapters(m4b)] == ["Opening", "Ending"]
    assert not (work / "a_book.tmp.m4b").exists()


@needs_ffmpeg
def test_a_book_with_no_usable_audio_publishes_nothing(tmp_path):
    """An M4B left by an earlier run is not this run's output."""
    work = tmp_path / "work"
    work.mkdir()
    stale = work / "a_book.m4b"
    stale.write_bytes(b"an m4b from an earlier run")
    audio = tmp_path / "audio"
    audio.mkdir()
    broken = audio / "track_001.mp3"
    broken.write_bytes(b"not audio at all")

    assembled = assemble_audio(
        AssemblyRequest(
            tracks=[Track(broken, "Opening")], work_dir=work, name="a_book"
        )
    )

    assert assembled.parts == ()
    assert assembled.written == ()
    assert assembled.failures != ()
    assert stale.read_bytes() == b"an m4b from an earlier run"


@needs_ffmpeg
def test_a_whole_book_that_ffmpeg_refuses_raises(tmp_path):
    """One file, one failure: the run stops rather than publishing nothing."""
    work = tmp_path / "work"
    work.mkdir()
    request = AssemblyRequest(
        tracks=_tracks(tmp_path, ("Opening", 1)), work_dir=work, name="a_book"
    )

    with patch(
        "audify.library.assembly.assemble_m4b",
        side_effect=subprocess.CalledProcessError(1, "ffmpeg"),
    ):
        with pytest.raises(subprocess.CalledProcessError):
            assemble_audio(request)


def test_a_request_without_audio_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least one track"):
        assemble_audio(
            AssemblyRequest(tracks=[], work_dir=tmp_path, name="a_book")
        )
    with pytest.raises(ValueError, match="No audio to assemble"):
        assemble_audio(
            AssemblyRequest(
                tracks=[Track(Path(tmp_path) / "gone.mp3", "Gone")],
                work_dir=tmp_path,
                name="a_book",
            )
        )


def test_a_track_is_never_split_across_parts():
    """Planning is arithmetic over durations: one track, one Part at least."""
    assert _plan_parts([], 1.0) == []
    # A book exactly at the limit is not cut.
    assert _plan_parts([1800.0, 1800.0], 1.0) == [[0, 1]]
    assert _plan_parts([1800.0, 1801.0], 1.0) == [[0], [1]]
    # A single track longer than the limit still gets a Part of its own.
    assert _plan_parts([7200.0, 60.0], 1.0) == [[0], [1]]


def test_a_track_with_no_readable_duration_gets_no_chapter(tmp_path):
    silent = Track(tmp_path / "quiet.mp3", "Quiet")
    with patch.object(AudioProcessor, "get_duration", return_value=0.0):
        assert chapter_marks([silent]) == ()


def test_a_gap_in_the_episode_numbers_is_reported(tmp_path):
    """Which Episodes a run never produced, for the item that publishes it."""
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    assert missing_episode_numbers(episodes) == ()
    assert missing_episode_numbers(None) == ()

    (episodes / "episode_001.mp3").write_bytes(b"")
    (episodes / "episode_004.mp3").write_bytes(b"")
    assert missing_episode_numbers(episodes) == (2, 3)

    # A run of part of a book holds only its own Episodes, and no gap.
    selection = tmp_path / "selection"
    selection.mkdir()
    (selection / "episode_003.mp3").write_bytes(b"")
    (selection / "episode_004.mp3").write_bytes(b"")
    assert missing_episode_numbers(selection) == ()

    # A file with no number in its name says nothing about the gaps.
    (selection / "episode_.mp3").write_bytes(b"")
    assert missing_episode_numbers(selection) == ()


@needs_ffmpeg
def test_a_part_with_no_usable_audio_is_a_failure_not_an_exception(tmp_path):
    """A Part the combiner refuses is recorded, like a Part FFmpeg refuses."""
    work = tmp_path / "work"
    work.mkdir()
    tracks = _tracks(tmp_path, ("One", 2), ("Two", 2))
    tracks[1].audio.write_bytes(b"not audio at all")
    request = AssemblyRequest(
        tracks=tracks,
        work_dir=work,
        name="a_book",
        tags=_book_tags,
        max_part_hours=3 / 3600,
    )

    with patch(
        "audify.utils.audio.AudioProcessor.get_duration",
        side_effect=lambda path: 2.0,
    ):
        assembled = assemble_audio(request)

    assert assembled.parts == ()
    assert assembled.written == (work / "a_book_part1.m4b",)
    assert len(assembled.failures) == 1
    assert "Part 2" in assembled.failures[0]


def test_an_encoder_error_leaves_no_temporary_file(tmp_path):
    """pydub reports a refused export as CouldntEncodeError, not OSError."""
    from pydub.exceptions import CouldntEncodeError

    work = tmp_path / "work"
    work.mkdir()
    audio = tmp_path / "track_001.mp3"
    audio.write_bytes(b"an mp3")
    request = AssemblyRequest(
        tracks=[Track(audio, "Opening")],
        work_dir=work,
        name="a_book",
    )

    def half_written(files, output, **_):
        Path(output).write_bytes(b"half an m4b")
        raise CouldntEncodeError("encoder refused")

    with (
        patch("audify.library.assembly.AudioProcessor.get_duration", return_value=1.0),
        patch(
            "audify.library.assembly.AudioProcessor.combine_audio_files",
            side_effect=half_written,
        ),
        pytest.raises(CouldntEncodeError),
    ):
        assemble_audio(request)

    assert not (work / "a_book.tmp.m4b").exists()
