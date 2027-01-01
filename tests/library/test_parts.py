"""Tests for what a run's Episodes come out as: one M4B, or ordered Parts."""

import logging

import pytest

from audify.library.adopt import read_chapters
from audify.library.assembly import chapter_marks, episode_tracks
from audify.utils.audio import AudioProcessor
from audify.utils.constants import MAX_PART_HOURS
from tests.fixtures.audio import aac_track, m4b_tags, silent_mp3
from tests.fixtures.capabilities import needs_ffmpeg
from tests.fixtures.creators import make_creator


def _episodes(tmp_path, *durations):
    """One Episode MP3 per duration, numbered from one, in their own folder."""
    episodes = tmp_path / "episodes"
    episodes.mkdir(parents=True, exist_ok=True)
    for number, seconds in enumerate(durations, start=1):
        silent_mp3(episodes / f"episode_{number:03d}.mp3", seconds)
    return episodes


def test_the_published_split_threshold_is_fourteen_hours():
    """Pin the threshold, because CONTEXT.md states it in prose.

    The glossary tells a reader that a book longer than fourteen hours is
    split into Parts. Prose cannot derive the figure, so this is what keeps
    the two in step: move the limit and update the sentence.
    """
    assert MAX_PART_HOURS == 14.0


@needs_ffmpeg
def test_the_split_message_states_the_limit_it_compared_against(
    tmp_path, monkeypatch, caplog
):
    """The split is announced with the limit in force, not a written figure.

    Six user facing strings used to write the figure by hand, so changing
    the limit left them stating the old one. One line announces the split
    now, and it reads the limit it compared against.
    """
    limit = 5 / 3600
    monkeypatch.setattr("audify.audiobook_creator.MAX_PART_HOURS", limit)
    creator = make_creator(
        tmp_path,
        episodes_path=_episodes(tmp_path, 2, 2, 2),
        chapter_titles=["One", "Two", "Three"],
    )

    with caplog.at_level(logging.INFO, logger="audify.library.assembly"):
        creator.create_m4b()

    announced = [
        record.message for record in caplog.records if "exceeds" in record.message
    ]
    assert announced, caplog.text
    assert f"{limit:.2f}h" in announced[0]
    assert "14" not in announced[0]


@needs_ffmpeg
def test_chapter_list_runs_continuously_across_episodes(tmp_path):
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    silent_mp3(episodes / "episode_001.mp3", 2)
    silent_mp3(episodes / "episode_002.mp3", 3)
    silent_mp3(episodes / "episode_003.mp3", 1)

    creator = make_creator(
        tmp_path,
        episodes_path=episodes,
        chapter_titles=["Prologue", "", "Epilogue"],
    )

    marks = creator._whole_book_chapters()

    assert [m.title for m in marks] == ["Prologue", "Episode 2", "Epilogue"]
    assert marks[0].start == 0.0
    for previous, current in zip(marks, marks[1:]):
        assert current.start == pytest.approx(previous.end)
    assert marks[-1].end == pytest.approx(6.0, abs=0.2)


def test_no_episodes_means_no_chapter_list(tmp_path):
    creator = make_creator(tmp_path, episodes_path=tmp_path / "missing")
    assert creator._whole_book_chapters() == []


@needs_ffmpeg
def test_a_book_within_the_limit_is_one_m4b_with_its_chapters(tmp_path):
    """The whole book: one file, the book's tags, one mark per Episode."""
    creator = make_creator(
        tmp_path,
        episodes_path=_episodes(tmp_path, 2, 3),
        chapter_titles=["Opening", "Ending"],
    )

    creator.create_m4b()

    m4b = creator.audiobook_path / f"{creator.file_name}.m4b"
    assert m4b.exists()
    assert not list(creator.audiobook_path.glob("*_part*.m4b"))
    assert [mark.title for mark in read_chapters(m4b)] == ["Opening", "Ending"]
    tags = m4b_tags(m4b)
    assert tags["title"] == "Test Book"
    assert tags["artist"] == "Test Author"
    assert "track" not in tags
    # verify.py falls back to this file when ffprobe is unavailable.
    assert (creator.audiobook_path / "chapters.txt").exists()
    assert creator.m4b_outputs == [m4b]


@needs_ffmpeg
def test_a_book_over_the_limit_becomes_ordered_parts(tmp_path, monkeypatch):
    """Over the limit: numbered Parts, each tagged n/N, and no whole book file."""
    # Five seconds of Part: the first two Episodes fit, the third does not.
    creator = make_creator(
        tmp_path,
        max_part_hours=5 / 3600,
        episodes_path=_episodes(tmp_path, 2, 2, 2),
        chapter_titles=["One", "Two", "Three"],
    )

    creator.create_m4b()

    parts = sorted(creator.audiobook_path.glob("*_part*.m4b"))
    assert [part.name for part in parts] == [
        f"{creator.file_name}_part1.m4b",
        f"{creator.file_name}_part2.m4b",
    ]
    assert not (creator.audiobook_path / f"{creator.file_name}.m4b").exists()
    assert creator.m4b_outputs == parts
    assert [m4b_tags(part)["track"] for part in parts] == ["1/2", "2/2"]
    assert all(m4b_tags(part)["title"] == "Test Book" for part in parts)
    # Each Part carries its own chapters, counted from the Part's start.
    assert [mark.title for mark in read_chapters(parts[0])] == ["One", "Two"]
    assert [mark.title for mark in read_chapters(parts[1])] == ["Three"]
    assert read_chapters(parts[1])[0].start == 0.0
    # The per Part metadata files are working files, not deliverables.
    assert not list(creator.audiobook_path.glob("chapters_part*.txt"))
    assert not list(creator.audiobook_path.glob("*.tmp.m4b"))


@needs_ffmpeg
def test_no_episodes_means_no_m4b_at_all(tmp_path):
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    creator = make_creator(tmp_path, episodes_path=episodes, chapter_titles=[])

    creator.create_m4b()

    assert not list(creator.audiobook_path.glob("*.m4b"))
    assert creator.m4b_outputs == []


@needs_ffmpeg
def test_a_missing_episode_does_not_shift_the_chapter_titles(tmp_path):
    """Episode 2 failed: chapter three keeps its own title, in both lists.

    The embedded chapters and the chapter list that goes into metadata.json
    have to name the same chapters, and the Episode number in the file name
    is what says which chapter an Episode narrates.
    """
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    silent_mp3(episodes / "episode_001.mp3", 2)
    silent_mp3(episodes / "episode_003.mp3", 2)
    creator = make_creator(
        tmp_path,
        episodes_path=episodes,
        chapter_titles=["Prologue", "Middle", "Epilogue"],
    )

    creator.create_m4b()

    m4b = creator.audiobook_path / f"{creator.file_name}.m4b"
    embedded = [mark.title for mark in read_chapters(m4b)]
    assert embedded == ["Prologue", "Epilogue"]
    assert embedded == [mark.title for mark in creator._whole_book_chapters()]


@needs_ffmpeg
def test_a_stale_temporary_m4b_does_not_become_the_run_output(tmp_path):
    """A resumed run re-encodes its Episodes, chapter marks and all."""
    creator = make_creator(
        tmp_path,
        episodes_path=_episodes(tmp_path, 2, 2),
        chapter_titles=["Opening", "Ending"],
    )
    # One second of audio from a run over other Episodes.
    aac_track(creator.audiobook_path / f"{creator.file_name}.tmp.m4b", seconds=1)

    creator.create_m4b()

    m4b = creator.audiobook_path / f"{creator.file_name}.m4b"
    assert [mark.title for mark in read_chapters(m4b)] == ["Opening", "Ending"]
    assert AudioProcessor.get_duration(str(m4b)) == pytest.approx(4, abs=0.3)
    assert not list(creator.audiobook_path.glob("*.tmp.m4b"))


@needs_ffmpeg
def test_an_episode_without_a_number_keeps_its_audio_and_its_chapter(tmp_path):
    """A stray episode_.mp3 sorts first: it is titled by its position.

    Its audio is part of the book, so it keeps a chapter entry and the next
    chapter starts after it, not at zero.
    """
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    silent_mp3(episodes / "episode_.mp3", 1)
    silent_mp3(episodes / "episode_001.mp3", 1)

    tracks = episode_tracks(episodes, ["One", "Two"])
    marks = chapter_marks(tracks)

    assert [track.title for track in tracks] == ["One", "One"]
    assert len(marks) == 2
    assert marks[1].start >= 1.0
