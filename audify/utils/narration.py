"""Narration length heuristic shared by the duration checks.

One home for the words per minute figure used to turn a script's word count
into the number of audio seconds a narrator is expected to need. Callers
compare that estimate against the measured duration of the rendered audio to
spot truncated or missing narration.

The estimate is deliberately crude; it exists to catch order of magnitude
mismatches, not to predict a real narrator.
"""

from __future__ import annotations

#: Expected words per minute for audiobook narration.
WORDS_PER_MINUTE = 75


def estimate_narration_seconds(word_count: int, minimum_minutes: float) -> float:
    """Estimate the narration length of *word_count* words, in seconds.

    Args:
        word_count: Number of words in the script.
        minimum_minutes: Floor applied to the estimate so a very short script
            still has a non zero expectation. Chapter level checks use half a
            minute; whole episode checks use a full minute. Stated by every
            caller, because a default here would silently disagree with the
            floor the caller meant.

    Returns:
        Estimated duration in seconds.
    """
    minutes = max(word_count / WORDS_PER_MINUTE, minimum_minutes)
    return minutes * 60
