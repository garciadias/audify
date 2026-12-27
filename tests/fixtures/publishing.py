"""Builders for Publish requests under test.

A :class:`~audify.library.publish.PublishRequest` names a Rendition, so a
test that only varies the audio, the ebook or the Book key does not have to
spell the rendition out; the ones that are about renditions pass ``task``,
``translate_to`` or ``folder_title``.
"""

from pathlib import Path
from typing import Any, Optional, Sequence

from audify.library.metadata import BookMetadata
from audify.library.publish import PublishRequest
from audify.library.rendition import Rendition


def make_request(
    library_root: Path,
    metadata: BookMetadata,
    audio: Sequence[Path],
    *,
    task: str = "audiobook",
    translate_to: Optional[str] = None,
    folder_title: Optional[str] = None,
    include_ebook: Optional[bool] = None,
    **kwargs: Any,
) -> PublishRequest:
    """A request to publish *audio* as *metadata*'s Library item.

    Args:
        library_root: The library the item goes into.
        metadata: Book metadata, already adjusted for the rendition.
        audio: The M4B, or every Part in order.
        task: The task that produced the audio.
        translate_to: The language the audio was translated into.
        folder_title: Folder name used instead of the title.
        include_ebook: Whether the Source ebook belongs inside the item.
            Defaults to carrying whatever ``source_ebook`` was given.
        **kwargs: The remaining PublishRequest fields (``book_key``,
            ``source_ebook``, ``cover``, ``selection``, ...).
    """
    source_ebook = kwargs.get("source_ebook")
    if include_ebook is None:
        include_ebook = source_ebook is not None
    return PublishRequest(
        library_root=library_root,
        rendition=Rendition(
            metadata=metadata,
            folder_title=folder_title or metadata.title,
            include_ebook=include_ebook,
            task=task,
            translation_target=translate_to,
        ),
        audio=list(audio),
        **kwargs,
    )
