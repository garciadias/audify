import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import wrap

from audify.utils.file_utils import PathManager


def contains_cjk(text: str) -> bool:
    """Check if text contains CJK (Chinese, Japanese, Korean) characters."""
    # Basic CJK Unicode ranges
    for char in text:
        if any(
            start <= ord(char) <= end
            for start, end in [
                (0x4E00, 0x9FFF),  # CJK Unified Ideographs
                (0x3400, 0x4DBF),  # CJK Extension A
                (0x20000, 0x2A6DF),  # CJK Extension B
                (0x2A700, 0x2B73F),  # CJK Extension C
                (0x2B740, 0x2B81F),  # CJK Extension D
                (0x2B820, 0x2CEAF),  # CJK Extension E
                (0x2CEB0, 0x2EBEF),  # CJK Extension F
                (0x3000, 0x303F),  # CJK Symbols and Punctuation
                (0xFF00, 0xFFEF),  # Halfwidth and Fullwidth Forms
            ]
        ):
            return True
    return False


_WHITESPACE_RUN = re.compile(r"\s+")
_PARAGRAPH_BREAK = re.compile(r"\n[^\S\n]*\n\s*")


def collapse_whitespace(text: str) -> str:
    """Collapse every whitespace run in *text* to one space, and strip it.

    The one place the narration path collapses whitespace. Every other
    stage on the way to the synthesiser (the readers, the audiobook
    cleaning) keeps the line structure its own rules need and delegates the
    collapse here, so a second collapse cannot silently disable a rule that
    matches on lines or a chunker that splits on blank lines.
    """
    return _WHITESPACE_RUN.sub(" ", text).strip()


def clean_text(text: str) -> str:
    """Clean text for TTS: normalize whitespace, fix punctuation spacing.

    Preserves content within brackets, parentheses, and quotes: only
    normalizes the whitespace around them. Removes bare << and >> markers
    that sometimes survive EPUB parsing.
    """
    # Collapse all whitespace runs to single spaces
    cleaned = collapse_whitespace(text)
    # Replace @ with 'a' to avoid TTS errors
    cleaned = cleaned.replace("@", "a")
    # Keep spaces before opening punctuation such as ¿ and ¡.
    cleaned = re.sub(r" ([.,!?;:-])", r"\1", cleaned)
    # Remove orphaned angle-bracket remnants from HTML parsing
    cleaned = cleaned.replace("<<", "\"").replace(">>", "\"")
    cleaned = re.sub(r"<[^>]*>", "", cleaned)
    # Remove the double spaces the tag removal leaves behind
    cleaned = collapse_whitespace(cleaned)
    # Remove multiple consecutive punctuation marks
    cleaned = re.sub(r"([.,!?;:¿¡]){2,}", r"\1", cleaned)
    return cleaned


def clean_text_preserving_lines(text: str) -> str:
    """Clean each line of *text* for TTS, keeping the line structure.

    What a reader hands the pipeline. :func:`clean_text` on the whole text
    collapses the newlines away with the rest of the whitespace, and the
    audiobook cleaning downstream matches on lines: a figure label at the
    start of one, a reference heading alone on one, a blank line between
    two paragraphs. Cleaning line by line normalises the same text without
    destroying what those rules read. Runs of blank lines become one.
    """
    lines = "\n".join(clean_text(line) for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", lines).strip()


def collapse_paragraph_whitespace(text: str) -> str:
    """Collapse the whitespace inside each paragraph of *text*.

    Paragraphs come back separated by exactly one blank line, which is the
    boundary the LLM chunker splits on, and everything else becomes single
    spaces. The last stage of the audiobook cleaning, once the rules that
    read lines have had their turn.
    """
    paragraphs = (collapse_whitespace(p) for p in _PARAGRAPH_BREAK.split(text))
    return "\n\n".join(p for p in paragraphs if p)


def combine_small_sentences(sentences: list[str], min_length: int = 10) -> list[str]:
    """Attach short pieces to a neighbour, including at the start of a chapter."""
    result: list[str] = []
    for sentence in sentences:
        if result and (len(sentence) < min_length or len(result[-1]) < min_length):
            result[-1] += " " + sentence
        else:
            result.append(sentence)
    return result


def break_too_long_sentences(sentences: list[str], max_length: int = 239) -> list[str]:
    if max_length < 1:
        raise ValueError("max_length must be positive")
    result: list[str] = []
    for sentence in sentences:
        # If sentence contains CJK characters and has few spaces,
        # split by character length.
        if (
            contains_cjk(sentence) and sentence.count(" ") < len(sentence) / 50
        ):  # heuristic
            # Split by character count
            start = 0
            while start < len(sentence):
                # Take up to max_length characters, but try punctuation boundaries.
                end = start + max_length
                if end >= len(sentence):
                    result.append(sentence[start:].strip())
                    break
                # Look for punctuation break in the last 20% of segment
                lookback = int(max_length * 0.2)
                punctuation_marks = "。！？；：.!?;:¿¡"
                break_pos = -1
                for i in range(end - 1, end - lookback - 1, -1):
                    if i >= start and sentence[i] in punctuation_marks:
                        break_pos = i + 1  # include punctuation
                        break
                if break_pos > start:
                    result.append(sentence[start:break_pos].strip())
                    start = break_pos
                else:
                    # No punctuation found, split at max_length
                    result.append(sentence[start:end].strip())
                    start = end
        else:
            # Prefer word boundaries, but also cap a single oversized word.
            result.extend(
                wrap(" ".join(sentence.split()), max_length, break_on_hyphens=False)
            )
    return result


def break_text_into_sentences(
    text: str, max_length: int = 5000, min_length: int = 20
) -> list[str]:
    # Western marks inside a word (3.2, U.S.) aren't sentence boundaries.
    # CJK punctuation can end a sentence without intervening whitespace.
    sentences = re.split(r"(?<=[.!?;:])\s+|(?<=[。！？；：])\s*", text)
    sentences = [s for s in sentences if s.strip()]
    # Apply the hard cap last: several short pieces can exceed it together.
    result = combine_small_sentences(sentences, min_length)
    result = break_too_long_sentences(result, max_length)
    # Parallelize the cleaning of the sentences
    with ThreadPoolExecutor() as executor:
        result = list(executor.map(clean_text, result))
    return result


def format_title_announcement(title: str) -> str:
    """Normalize a chapter title into the sentence spoken to announce it.

    Replaces underscores with spaces (file-stem titles), collapses whitespace,
    and guarantees sentence-final punctuation so the TTS engine reads the title
    as a complete sentence. Returns an empty string for blank titles.

    Used both by the synthesizers (to build the spoken announcement) and by the
    QA fidelity check (to build the head-window reference that matches the
    announced audio).
    """
    announcement = " ".join(title.replace("_", " ").split())
    if not announcement:
        return ""
    if announcement[-1] not in ".!?":
        announcement += "."
    return announcement


def get_file_extension(file_path: str) -> str:
    return Path(file_path).suffix


def get_file_name_title(title: str) -> str:
    """Convert a title to a filesystem-safe snake_case name.

    Delegates to ``PathManager.clean_file_name`` so the logic lives in one place.
    """
    return PathManager.clean_file_name(title)
