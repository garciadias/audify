"""The creator's construction contract.

A creator is complete when ``__init__`` returns, and the shared builder is
held to the same standard: an override it cannot place is refused instead of
becoming a stray attribute. Both halves are pinned here because the
production code now reads this state directly, with no fallback to fall back
on.
"""

from pathlib import Path

import pytest

from audify.audiobook_creator import AudiobookCreator
from tests.fixtures.creators import make_creator

RUN_STATE = ("_chunk_count", "m4b_outputs", "published_item")


def test_run_state_is_per_instance_and_set_by_init(tmp_path):
    """The run state a finished run writes belongs to the instance."""
    first = make_creator(tmp_path / "first")
    second = make_creator(tmp_path / "second")

    for name in RUN_STATE:
        assert name in vars(first), f"__init__ does not set {name}"
        assert name not in vars(AudiobookCreator), f"{name} is still a class default"

    assert first.m4b_outputs == []
    assert first.published_item is None
    assert first._chunk_count is None

    # A list shared through the class would carry one run's Parts into the next.
    first.m4b_outputs.append(Path("part1.m4b"))
    assert second.m4b_outputs == []


def test_make_creator_refuses_an_override_the_creator_cannot_take(tmp_path):
    """A misspelled constructor keyword fails the test instead of passing it."""
    with pytest.raises(TypeError, match="langauge"):
        make_creator(tmp_path, langauge="pt")

    # The real keyword still reaches the constructor.
    assert make_creator(tmp_path, language="pt").language == "pt"
