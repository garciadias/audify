#!/usr/bin/env python3
"""
Helper functions for Audify CLI - Factory and utility functions for conversion.
"""

from audify.audiobook_creator import (
    AudiobookCreator,
    AudiobookEpubCreator,
    AudiobookPdfCreator,
)


def get_creator(
    file_extension: str,
    path: str,
    language: str,
    voice: str,
    model_name: str,
    translate: str | None,
    save_text: bool,
    llm_base_url: str,
    llm_model: str,
    max_chapters: int | None,
    confirm: bool,
    output_dir: str | None = None,
    tts_provider: str | None = None,
    task: str | None = None,
    prompt_file: str | None = None,
    mode: str = "full",
    warn_stop: bool = False,
    fidelity_check: bool = False,
    library_root: str | None = None,
    chapter_selection: list[int] | None = None,
    replace_item: bool = False,
) -> AudiobookCreator:
    """Get the appropriate AudiobookCreator subclass based on file extension.

    Args:
        file_extension: The file extension (e.g., '.epub', '.pdf').
        chapter_selection: Chapters to narrate as 1-based numbers (from
            ``--chapters``), EPUB only; None narrates every chapter.
        replace_item: Re-publish over a Library item made from other
            chapters (``--replace-item``).
        task: Task name for prompt selection (e.g., 'audiobook', 'podcast').
        prompt_file: Path to a custom prompt file.

    Returns:
        The corresponding AudiobookCreator subclass.

    Raises:
        TypeError: If the file extension is unsupported.
    """
    if file_extension == ".epub":
        return AudiobookEpubCreator(
            path=path,
            language=language,
            voice=voice,
            model_name=model_name,
            translate=translate,
            save_text=save_text,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            max_chapters=max_chapters,
            confirm=confirm,
            output_dir=output_dir,
            tts_provider=tts_provider,
            task=task,
            prompt_file=prompt_file,
            mode=mode,
            warn_stop=warn_stop,
            fidelity_check=fidelity_check,
            library_root=library_root,
            chapter_selection=chapter_selection,
            replace_item=replace_item,
        )
    elif file_extension == ".pdf":
        # remove max_chapters for PDF
        return AudiobookPdfCreator(
            path=path,
            language=language,
            voice=voice,
            model_name=model_name,
            translate=translate,
            save_text=save_text,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            confirm=confirm,
            output_dir=output_dir,
            tts_provider=tts_provider,
            task=task,
            prompt_file=prompt_file,
            mode=mode,
            warn_stop=warn_stop,
            fidelity_check=fidelity_check,
            library_root=library_root,
            replace_item=replace_item,
        )
    else:
        raise TypeError(f"Unsupported file format '{file_extension}'")
