"""Everything one run was asked to do, as one value built at the entry point.

A run's settings used to travel as twenty one constructor keywords plus a few
environment reads at the point of use, so every entry point (the CLI, the REST
API, the per file runs of a directory run) carried its own copy of the defaults
and of the rules between them, and they had already drifted apart. This module
holds them once.

The value says what the run is *for*, not only which values it was given:

- :class:`Delivery` is a sum type. A run either publishes into a Library root
  (:class:`PublishTo`, which carries the root and whether a Library item made
  from other chapters may be replaced) or it does not (:class:`NoDelivery`,
  which carries the reason, so a log line can say why nothing was published).
  There is no nullable library root to forget to pass.
- :meth:`RunSettings.enrichment_allowed` and
  :meth:`RunSettings.selection_label` answer the two questions the creator and
  the Library modules ask about a run, so they do not have to re-derive them.

Where the rules live. Invariants that hold for every run are checked in
:meth:`RunSettings.__post_init__`: the mode is one of the three the graph
dispatches on, and a Library root never overlaps the Work directory
(ADR-0003). Rules about *which entry point* accepted an option are checked in
the adapter for that entry point (:meth:`RunSettings.for_book`,
:meth:`RunSettings.for_upload`), because that is where the option is parsed and
where a refusal can be phrased for the person who typed it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Optional, Union

from audify.library.publish import check_separate, resolve_library_root
from audify.utils.chapter_selection import selection_label
from audify.utils.constants import (
    DEFAULT_SPEAKER,
    DEFAULT_TTS_PROVIDER,
    OLLAMA_API_BASE_URL,
    OLLAMA_DEFAULT_MODEL,
    OUTPUT_BASE_DIR,
    TTS_MODEL,
)

Mode = Literal["full", "process", "synthesize"]
MODES: tuple[str, ...] = ("full", "process", "synthesize")

# The voice the documented CLI examples narrate with. It is not
# DEFAULT_SPEAKER, which the REST form and the synthesizers fall back to, so
# the same book gets a different Narrator depending on the door it came
# through. Unifying them changes what an existing caller hears, so the two
# defaults stay where they are until the choice is made.
CLI_DEFAULT_VOICE = "af_bella"

# Reasons a run delivers nothing. They are logged, so they read as prose.
NOT_CONFIGURED = "no Library root is configured"
INNER_RUN = "it is one file of a directory run"


@dataclass(frozen=True)
class NoDelivery:
    """This run publishes no Library item, for the reason it carries."""

    reason: str


@dataclass(frozen=True)
class PublishTo:
    """This run publishes its finished book into *library_root*.

    Attributes:
        library_root: the folder the audiobook server scans.
        replace_item: replace a Library item that was made from other
            chapters, instead of refusing (``--replace-item``).
    """

    library_root: Path
    replace_item: bool = False


Delivery = Union[NoDelivery, PublishTo]


@dataclass(frozen=True)
class Narration:
    """Who speaks the audio, in which language."""

    voice: str
    tts_provider: str
    voice_model: Optional[str] = None
    # What the run asked for; None means "detect it from the source".
    language: Optional[str] = None
    translate: Optional[str] = None


@dataclass(frozen=True)
class Scripting:
    """How the narration Script is made from the book's text."""

    task: str = "audiobook"
    prompt_file: Optional[Path] = None
    llm_base_url: str = OLLAMA_API_BASE_URL
    llm_model: str = OLLAMA_DEFAULT_MODEL
    save_text: bool = True


@dataclass(frozen=True)
class Scope:
    """Which chapters of the book the run covers."""

    # 1-based chapter numbers (``--chapters``); None narrates every chapter.
    chapter_selection: Optional[tuple[int, ...]] = None
    max_chapters: Optional[int] = None


@dataclass(frozen=True)
class Checks:
    """What the run verifies, and whether it stops to ask."""

    use_graph: bool = False
    fidelity_check: bool = False
    warn_stop: bool = False
    # Ask before narrating. The CLI flag is the negative (``--confirm/-y``
    # skips the question), inverted once, in for_book.
    confirm: bool = True


@dataclass(frozen=True)
class RunSettings:
    """One run's settings, built once at the entry point and never mutated."""

    source: Path
    work_dir: Path
    narration: Narration
    scripting: Scripting = Scripting()
    scope: Scope = Scope()
    delivery: Delivery = NoDelivery(NOT_CONFIGURED)
    mode: Mode = "full"
    checks: Checks = Checks()

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(
                f"Invalid mode '{self.mode}': expected 'full', 'process', "
                "or 'synthesize'"
            )
        if isinstance(self.delivery, PublishTo):
            check_separate(self.delivery.library_root, self.work_dir)

    @property
    def publishes(self) -> bool:
        """Whether this run ends by publishing a Library item."""
        return isinstance(self.delivery, PublishTo)

    def enrichment_allowed(self) -> bool:
        """Whether Metadata enrichment may spend catalogue and LLM calls.

        A run that publishes needs complete Book metadata, so it pays for it.
        A run that publishes nothing writes no ``metadata.json``, so it does
        not. The operator switch that disables catalogue lookup for the whole
        machine is a separate question, answered where the lookup is made.
        """
        return self.publishes

    def selection_label(self) -> Optional[str]:
        """The chapters this run asked for, canonically; None for the book."""
        selection = (
            list(self.scope.chapter_selection)
            if self.scope.chapter_selection
            else None
        )
        return selection_label(selection, self.scope.max_chapters)

    @classmethod
    def for_book(
        cls,
        source: str | Path,
        *,
        skip_confirmation: bool = False,
        use_graph: bool = False,
        **keywords: Any,
    ) -> "RunSettings":
        """Settings for a book a person asked for on the command line.

        *keywords* are the settings themselves, named as
        :meth:`from_creator_keywords` names them. The two parameters spelled
        out here are the ones the command line words differently:
        ``--confirm/-y`` skips the question, so it is the negative of the
        ``confirm`` setting, and ``--graph`` chooses the pipeline rather than
        anything the creator is built with.

        Raises:
            ValueError: when the chapter selection cannot apply to this
                source, or the fidelity check was asked for without the
                pipeline that runs it.
        """
        source_path = Path(source)
        if source_path.suffix.lower() != ".epub":
            if keywords.get("chapter_selection"):
                raise ValueError(
                    "A chapter selection applies to an EPUB only; "
                    f"{source_path.suffix or 'this source'} is one chapter."
                )
            if keywords.get("max_chapters"):
                raise ValueError(
                    "A chapter limit applies to an EPUB only; "
                    f"{source_path.suffix or 'this source'} is one chapter."
                )
        if keywords.get("fidelity_check") and not use_graph:
            raise ValueError(
                "The fidelity check runs in the graph pipeline only; "
                "ask for the graph as well."
            )
        settings = cls.from_creator_keywords(
            source_path,
            # The flag says "skip the question"; the run setting says "ask".
            # Inverted here and nowhere else.
            confirm=not skip_confirmation,
            **keywords,
        )
        return replace(settings, checks=replace(settings.checks, use_graph=use_graph))

    @classmethod
    def for_upload(
        cls,
        source: str | Path,
        *,
        work_dir: str | Path,
        voice: str = DEFAULT_SPEAKER,
        use_graph: bool = False,
        **keywords: Any,
    ) -> "RunSettings":
        """Settings for a file uploaded to the REST API.

        An upload is never asked a question (there is nobody at a terminal)
        and its Work directory is the request's temporary directory. The
        settings the form does not offer keep their defaults, including the
        Library root: an upload publishes wherever the operator's root points,
        which is how it behaves today. Whether a REST upload should be able to
        write into the library at all, and through which form field, is the
        operator's call.

        Raises:
            ValueError: when the chapter selection cannot apply to this
                source.
        """
        source_path = Path(source)
        if source_path.suffix.lower() != ".epub":
            if keywords.get("chapter_selection"):
                raise ValueError(
                    "chapters applies to EPUB uploads only; a PDF is one chapter"
                )
            if keywords.get("max_chapters"):
                raise ValueError(
                    "max_chapters applies to EPUB uploads only; a PDF is one chapter"
                )
        settings = cls.from_creator_keywords(
            source_path,
            work_dir=work_dir,
            # The form's own voice default, which is not the command line's.
            voice=voice,
            confirm=False,
            **keywords,
        )
        return replace(settings, checks=replace(settings.checks, use_graph=use_graph))

    @classmethod
    def from_creator_keywords(
        cls,
        source: str | Path,
        *,
        work_dir: Optional[str | Path] = None,
        language: Optional[str] = None,
        voice: str = CLI_DEFAULT_VOICE,
        voice_model: Optional[str] = TTS_MODEL,
        tts_provider: Optional[str] = None,
        translate: Optional[str] = None,
        task: Optional[str] = None,
        prompt_file: Optional[str | Path] = None,
        llm_base_url: str = OLLAMA_API_BASE_URL,
        llm_model: str = OLLAMA_DEFAULT_MODEL,
        save_text: bool = True,
        mode: str = "full",
        chapter_selection: Optional[list[int]] = None,
        max_chapters: Optional[int] = None,
        confirm: bool = True,
        warn_stop: bool = False,
        fidelity_check: bool = False,
        library_root: Optional[str | Path] = None,
        replace_item: bool = False,
    ) -> "RunSettings":
        """Settings for a creator that was still built keyword by keyword.

        The creators accept one keyword per setting, and the entry points that
        have not been moved yet still call them that way. This gathers those
        keywords into the value, so a creator has one settings object however
        it was built. It applies the invariants only: the rules that belong to
        an entry point are checked by that entry point's adapter, because
        these keywords never carried them. ``confirm`` here means "ask", as
        the keyword does, not "skip the question" as the flag does.
        """
        return cls(
            source=Path(source),
            work_dir=_resolve_work_dir(work_dir),
            narration=Narration(
                voice=voice,
                tts_provider=tts_provider or DEFAULT_TTS_PROVIDER,
                voice_model=voice_model,
                language=language,
                translate=translate,
            ),
            scripting=Scripting(
                task=task or "audiobook",
                prompt_file=Path(prompt_file) if prompt_file else None,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
                save_text=save_text,
            ),
            scope=Scope(
                chapter_selection=tuple(chapter_selection)
                if chapter_selection
                else None,
                max_chapters=max_chapters,
            ),
            delivery=_delivery(library_root, replace_item),
            mode=_mode(mode),
            checks=Checks(
                fidelity_check=fidelity_check,
                warn_stop=warn_stop,
                confirm=confirm,
            ),
        )

    def inner_run(self, *, source: str | Path, work_dir: str | Path) -> "RunSettings":
        """Settings for one file of a directory run.

        The narration, the Script task and the mode are the directory run's;
        the scope is the whole file, nothing is asked at a terminal, and no
        quality check of the directory run applies to a single file.

        The delivery is the directory run's as well, which is what happens
        today: one Library item per file. A folder of articles is not a book,
        so whether such a run should deliver anything at all, and as what, is
        the owner's call; until it is made, nothing here changes.
        """
        return replace(
            self,
            source=Path(source),
            work_dir=Path(work_dir).resolve(),
            scope=Scope(),
            checks=Checks(confirm=False),
        )


def _mode(mode: str) -> Mode:
    """Narrow a mode string to the three the graph dispatches on."""
    if mode not in MODES:
        raise ValueError(
            f"Invalid mode '{mode}': expected 'full', 'process', or 'synthesize'"
        )
    # The membership test above is the narrowing mypy cannot see.
    return mode  # type: ignore[return-value]


def _resolve_work_dir(work_dir: Optional[str | Path]) -> Path:
    """The folder a run keeps its working files in, as an absolute path."""
    return Path(work_dir or OUTPUT_BASE_DIR).resolve()


def _delivery(library_root: Optional[str | Path], replace_item: bool) -> Delivery:
    """Publish into the given Library root, else into the configured one.

    Reading the environment here, at the edge, is what keeps it out of the
    creator: a settings value either names a Library root or says it has
    none, and nothing downstream falls back to a variable.
    """
    root = resolve_library_root(library_root)
    if root is None:
        return NoDelivery(NOT_CONFIGURED)
    return PublishTo(library_root=root, replace_item=replace_item)
