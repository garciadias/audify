"""Matching a chapter heading against the title the narration announces.

Audify speaks a chapter's title before narrating the chapter, so a chapter
whose text opens with its own heading would be heard twice (issue #82). The
two strings rarely match character for character: a heading set in capitals
announces a mixed-case title, a CJK title carries a space the heading lacks,
and a title translated on its own is punctuated differently from the
translated heading. The comparison therefore runs over NFKC normalised,
case-folded text with whitespace and punctuation dropped, while the cut is
made in the original text so the body keeps its own spelling.
"""

import unicodedata
from typing import Iterator, Optional

# What may separate a heading from the body text it introduces. Dropped with
# the heading; quotation marks are not, so narration that opens with a quote
# keeps it.
_HEADING_SEPARATORS = ".,:;!?-–—·…*" + "。．、，：；！？"


def _comparable(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(index, character)`` for every character that carries meaning.

    *index* is the character's position in *text*, so a match can be cut out
    of the original. Whitespace and punctuation are skipped and the rest is
    NFKC normalised and case-folded, which is what makes ``ONE: A Grin`` and
    ``One A Grin`` the same run of characters.
    """
    for index, character in enumerate(text):
        for folded in unicodedata.normalize("NFKC", character).casefold():
            if folded.isspace() or unicodedata.category(folded).startswith("P"):
                continue
            yield index, folded


def strip_announced_title(text: str, title: Optional[str]) -> str:
    """Return *text* without the leading heading that *title* announces.

    The heading and whatever separates it from the body are removed only when
    *text* really does open with *title*; a title that appears later in the
    text, a text that opens with something else and a text with no title to
    announce all come back unchanged. So does a text that is nothing but its
    own heading, because the episode would otherwise have nothing to narrate.

    Callers that announce a title pass the title they are about to speak, in
    the language the text is still written in; callers that announce nothing
    do not call this at all.
    """
    wanted = [character for _, character in _comparable(title or "")]
    if not wanted:
        return text

    matched = 0
    cut = None
    for index, character in _comparable(text):
        if character != wanted[matched]:
            return text
        matched += 1
        if matched == len(wanted):
            cut = index + 1
            break
    if cut is None:
        # The text ran out inside the title: it is a fragment of the heading,
        # not a heading followed by a chapter.
        return text

    while cut < len(text) and (text[cut].isspace() or text[cut] in _HEADING_SEPARATORS):
        cut += 1
    body = text[cut:]
    return body if body.strip() else text
