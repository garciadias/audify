"""Tests for long books: ordered Parts and one continuous chapter list."""

import pytest

from audify.utils.constants import MAX_PART_HOURS
from tests.fixtures.audio import silent_mp3
from tests.fixtures.capabilities import needs_ffmpeg
from tests.fixtures.creators import make_creator


def test_the_published_split_threshold_is_fourteen_hours():
    """Pin the threshold, because six user-facing strings restate it.

    audify/text_to_speech.py and audify/audiobook_creator.py write "14 hours"
    into log lines and messages rather than deriving it from the constant, so
    moving MAX_PART_HOURS without this test leaves those strings wrong and
    nothing else notices.
    """
    assert MAX_PART_HOURS == 14.0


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
