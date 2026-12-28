
import pytest

from audify.utils.text import (
    break_text_into_sentences,
    break_too_long_sentences,
    clean_text,
    combine_small_sentences,
    format_title_announcement,
    get_file_extension,
    get_file_name_title,
)


@pytest.fixture
def pdf_file_create(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_text("This is a test PDF file.")
    return pdf_path


def test_text_is_cleaned(readers):
    for reader in readers:
        cleaned_text = clean_text(reader.read())
        assert cleaned_text
        assert ".." not in cleaned_text
        assert "  " not in cleaned_text
        assert "\n" not in cleaned_text
        assert "//" not in cleaned_text


def test_clean_text():
    text = " This is a test text.  With  multiple spaces, tabs\t, and newlines\n."
    expected = "This is a test text. With multiple spaces, tabs, and newlines."
    assert clean_text(text) == expected


def test_combine_small_sentences():
    sentences = ["This is a test.", "Short.", "Another test sentence."]
    expected = ["This is a test. Short.", "Another test sentence."]
    assert combine_small_sentences(sentences, min_length=10) == expected


def test_break_too_long_sentences():
    sentences = [
        "This is a very long sentence that needs to be broken into smaller parts."
    ]
    expected = [
        "This is a very long sentence that needs to be",
        "broken into smaller parts.",
    ]
    assert break_too_long_sentences(sentences, max_length=50) == expected


def test_break_text_into_sentences():
    text = "This is a test. This is another test sentence."
    expected = ["This is a test.", "This is another test sentence."]
    assert break_text_into_sentences(text, max_length=50, min_length=10) == expected


@pytest.mark.parametrize(
    "text",
    [
        "ZERO:",
        "Sí. ¿Cuándo? ¡Mañana!",
        "1. ONE: The opening line of this chapter.",
        "Ruas em transe: A primeira frase deste capítulo.",
        "The U.S. economy grew 3.2% in 2024, said Dr. Smith of the U.K. Treasury.",
        "In D.C. the price rose to $3.3 million, up 61.6 percent.",
        "The temperature increased by 1.5 °C.",
    ],
)
def test_sentence_splitting_preserves_narration(text):
    assert " ".join(break_text_into_sentences(text)) == text


def test_leading_fragment_joins_next_sentence():
    text = "ONE: This is the first sentence. This is the next sentence."
    assert break_text_into_sentences(text) == [
        "ONE: This is the first sentence.",
        "This is the next sentence.",
    ]


def test_sentence_boundaries_without_spaces():
    text = "图2.1。第二句！第三句？"
    assert break_text_into_sentences(text, min_length=1) == [
        "图2.1。",
        "第二句！",
        "第三句？",
    ]


def test_long_words_and_short_fragments_respect_limit():
    text = "Start: abcdefghijklmnopqrstuvwxyz. Yes! No. End."
    pieces = break_text_into_sentences(text, min_length=6, max_length=10)
    assert all(0 < len(piece) <= 10 for piece in pieces)
    assert "".join(pieces).replace(" ", "") == text.replace(" ", "")


def test_nonpositive_length_is_rejected():
    with pytest.raises(ValueError, match="max_length"):
        break_too_long_sentences(["第一句。"], max_length=0)


def test_get_file_extension():
    assert get_file_extension("test.wav") == ".wav"


def test_get_file_name_title():
    title = "This is a Test Title!"
    expected = "this_is_a_test_title"
    assert get_file_name_title(title) == expected


def test_format_title_announcement_adds_final_period():
    assert format_title_announcement("Chapter One") == "Chapter One."


@pytest.mark.parametrize("title", ["What Now?", "Onward!", "The End."])
def test_format_title_announcement_keeps_existing_punctuation(title):
    assert format_title_announcement(title) == title


def test_format_title_announcement_normalizes_whitespace_and_underscores():
    assert format_title_announcement("  my_article   title ") == "my article title."


@pytest.mark.parametrize("title", ["", "   ", "___"])
def test_format_title_announcement_blank_titles(title):
    assert format_title_announcement(title) == ""
