#!/usr/bin/env python3
"""Pick the creator that reads the run's source file."""

from audify.audiobook_creator import (
    AudiobookCreator,
    AudiobookEpubCreator,
    AudiobookPdfCreator,
)
from audify.run_settings import RunSettings


def get_creator(file_extension: str, settings: RunSettings) -> AudiobookCreator:
    """The creator that reads *file_extension*, built from the run's settings.

    Args:
        file_extension: the source file's extension, as ``get_file_extension``
            reports it (e.g. '.epub').
        settings: everything the run was asked to do. It names the source
            file, so nothing else is passed along here.

    Returns:
        The creator for that kind of file.

    Raises:
        TypeError: when no creator reads that kind of file.
    """
    if file_extension == ".epub":
        return AudiobookEpubCreator(settings=settings)
    elif file_extension == ".pdf":
        return AudiobookPdfCreator(settings=settings)
    else:
        raise TypeError(f"Unsupported file format '{file_extension}'")
