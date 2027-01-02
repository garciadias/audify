"""Dropping the heading that the spoken announcement already says.

Audify speaks a chapter's title before narrating the chapter, so a chapter
whose text opens with that same heading is heard twice (issue #82). The
comparison has to be tolerant: the heading and the announced title differ in
case, spacing and punctuation, and a translated pair need not agree on either.
"""

import pytest

from audify.utils.titles import strip_announced_title

GRIN = "One: A Grin Without a Cat"
CJK_TITLE = "第一章 中美经贸关系的变局与重构"


def test_a_heading_in_another_case_is_dropped():
    """The Hyperpolitics shape: the heading shouts the announced title."""
    text = "ONE: A Grin Without a Cat\n\nThe photographs come in a bright bundle."

    assert (
        strip_announced_title(text, GRIN) == "The photographs come in a bright bundle."
    )


def test_a_cjk_heading_whose_spacing_differs_is_dropped():
    """The 缠斗 shape: the title carries a space the heading lacks."""
    text = "第一章中美经贸关系的变局与重构 2008年全球金融危机。"

    assert strip_announced_title(text, CJK_TITLE) == "2008年全球金融危机。"


def test_a_text_that_does_not_open_with_its_title_is_unchanged():
    """The Abolish Silicon Valley shape: no heading to drop."""
    text = "The photographs come in a bright bundle."

    assert strip_announced_title(text, GRIN) == text


def test_a_title_that_only_appears_later_is_kept():
    text = "The photographs come first. One: A Grin Without a Cat closes the set."

    assert strip_announced_title(text, GRIN) == text


def test_a_heading_separated_by_sentence_punctuation_loses_the_separator():
    text = "Chapter One. The photographs come in a bright bundle."

    assert (
        strip_announced_title(text, "Chapter One")
        == "The photographs come in a bright bundle."
    )


def test_an_underscored_file_stem_title_matches_the_spaced_heading():
    """A directory run announces the file name, spaces restored."""
    text = "A Grin Without a Cat\n\nThe photographs come in a bright bundle."

    assert (
        strip_announced_title(text, "A_Grin_Without_a_Cat")
        == "The photographs come in a bright bundle."
    )


def test_the_body_keeps_its_opening_quote():
    text = 'ONE: A Grin Without a Cat\n\n"The photographs," she said.'

    assert strip_announced_title(text, GRIN) == '"The photographs," she said.'


def test_a_text_that_is_only_its_heading_is_kept():
    """Dropping it would leave the episode with nothing to narrate."""
    text = "ONE: A Grin Without a Cat"

    assert strip_announced_title(text, GRIN) == text


def test_a_text_shorter_than_the_title_is_kept():
    assert strip_announced_title("One: A Grin", GRIN) == "One: A Grin"


@pytest.mark.parametrize("title", ["", "   ", "...", None])
def test_no_title_leaves_the_text_alone(title):
    """Nothing is announced, so the heading is all the listener would get."""
    text = "ONE: A Grin Without a Cat\n\nThe photographs come in a bright bundle."

    assert strip_announced_title(text, title) == text


def test_the_paragraph_break_after_the_heading_does_not_survive():
    """Whatever separated heading from body goes with the heading."""
    text = "One: A Grin Without a Cat\n\n\n   The photographs come."

    assert strip_announced_title(text, GRIN) == "The photographs come."
