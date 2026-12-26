from __future__ import annotations

from audify.qa.state import GraphState
from audify.readers.ebook import EpubReader
from audify.utils.chapter_selection import filter_chapters, kept_chapter_numbers


def read_node(state: GraphState) -> dict:
    """Extract chapters and titles from the source file via the existing reader."""
    creator = state["creator"]

    creator.progress.set_phase("Reading")

    if isinstance(creator.reader, EpubReader):
        chapters = creator.reader.get_chapters()
    else:
        chapters = [creator.reader.cleaned_text]

    total_chapters = len(chapters)
    chapters = filter_chapters(
        chapters, creator.chapter_selection, creator.max_chapters
    )
    if creator.chapter_selection:
        creator.source_chapter_numbers = kept_chapter_numbers(
            total_chapters, creator.chapter_selection, creator.max_chapters
        )

    chapter_titles = []
    for i, chapter_content in enumerate(chapters, 1):
        if isinstance(creator.reader, EpubReader):
            title = str(creator.reader.get_chapter_title(chapter_content))
        else:
            title = f"Chapter {i}"
        chapter_titles.append(title)

    return {
        "chapters": chapters,
        "chapter_titles": chapter_titles,
        "retry_budget": {},
        "best_wer": {},
        "flags": {},
    }
