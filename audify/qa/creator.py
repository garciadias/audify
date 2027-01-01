"""The creator interface the QA graph drives.

:class:`QaCreator` declares every member the graph and its nodes read or set
on the creator without a default, so mypy checks the graph against the
interface instead of against one concrete class. It is a structural
:class:`typing.Protocol`: nothing inherits from it, and any object with these
members can be driven by the graph.

Optional members are deliberately absent. A dozen names are read with
``getattr(creator, name, default)`` (``mode``, ``fidelity_check``,
``wer_threshold``, ``llm_client``, ``stt_client`` and the rest): a creator
that does not have them gets the default, which is the point, and declaring
them here would force every creator to define them.

:class:`~audify.audiobook_creator.AudiobookCreator` and its subclasses satisfy
this interface. ``DirectoryAudiobookCreator`` does not: a directory run has no
single reader, no chapter selection and no per chapter script generation, and
it is narrated by its own path rather than by the graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Protocol, Union, runtime_checkable

if TYPE_CHECKING:
    from audify.readers.ebook import EpubReader
    from audify.readers.pdf import PdfReader
    from audify.utils.api_config import TTSAPIConfig
    from audify.utils.progress import ProgressIndicator


@runtime_checkable
class QaCreator(Protocol):
    """What a creator must offer for the QA graph to run it end to end.

    Grouped as the graph uses it: the run's own state, the source it reads,
    where it writes, and the work it is asked to do.
    """

    # --- the run's own state -------------------------------------------
    #: Phase, counter and table of contents reporting for every node.
    progress: "ProgressIndicator"
    #: Narrated chapter titles, in episode order; nodes append to it.
    chapter_titles: List[str]
    #: Whether the run pauses for the reader to confirm the chapter list.
    confirm: bool

    # --- the source ----------------------------------------------------
    #: The reader the chapters come from; EPUB readers expose chapter titles.
    reader: Union["EpubReader", "PdfReader"]
    #: 1-based chapter numbers to narrate, or None for the whole book.
    chapter_selection: Optional[List[int]]
    #: Upper bound on how many chapters are narrated, or None for all.
    max_chapters: Optional[int]
    #: The book's own chapter number for each episode, set when a selection
    #: filtered the chapters, so the table of contents can label them.
    source_chapter_numbers: Optional[List[int]]

    # --- where the run writes ------------------------------------------
    #: The run's work folder, and the path the graph returns.
    audiobook_path: Path
    #: Where generated scripts are saved and reloaded from.
    scripts_path: Path
    #: Where synthesized episodes are written.
    episodes_path: Path

    # --- the work ------------------------------------------------------
    def verify_tts_provider_available(self) -> None:
        """Fail fast when the configured TTS provider cannot narrate."""

    def get_tts_config(self) -> "TTSAPIConfig":
        """The resolved TTS provider configuration, for its batch limits."""

    def generate_audiobook_script(
        self, chapter_text: str, chapter_number: int, language: Optional[str] = None
    ) -> str:
        """Turn one chapter's text into its narration script."""

    def synthesize_episode(
        self,
        audiobook_script: str,
        episode_number: int,
        max_text_length: Optional[int] = None,
        title: Optional[str] = None,
    ) -> Path:
        """Narrate one script and return the episode audio."""

    def save_chapter_titles(self) -> None:
        """Persist the chapter titles for a later synthesize only run."""

    def load_chapter_titles(self) -> list[str]:
        """The chapter titles a previous process only run saved."""

    def validate_chapters(self, script_word_counts: list[tuple[str, int]]) -> None:
        """Report the per chapter word counts and warn about short ones."""

    def create_m4b(self) -> None:
        """Assemble the episodes into the finished audiobook."""
