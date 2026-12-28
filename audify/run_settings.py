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
- :attr:`RunSettings.publishes`, :attr:`RunSettings.enriches` and
  :meth:`RunSettings.selection_label` answer the questions the creator and the
  Library modules ask about a run, so they do not have to re-derive them.
  Metadata enrichment is a question of its own ("may I spend catalogue and LLM
  calls"), which is not the same question as "may I write into the library":
  it follows the delivery only until the run states it
  (:attr:`RunSettings.enrich_metadata`).

Where the rules live. Invariants that hold for every run are checked in
:meth:`RunSettings.__post_init__`: the mode is one of the three the graph
dispatches on, and a Library root never overlaps the Work directory
(ADR-0003). Rules about *which entry point* accepted an option are checked in
the adapter for that entry point (:meth:`RunSettings.for_book`,
:meth:`RunSettings.for_upload`), because that is where the option is parsed and
where a refusal can be phrased for the person who typed it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Optional, Union

from audify.library.publish import check_separate, resolve_library_root
from audify.utils.chapter_selection import selection_label
from audify.utils.constants import (
    DEFAULT_SPEAKER,
    MAX_PART_HOURS,
    OUTPUT_BASE_DIR,
    mojibake_threshold_default,
    nonword_ratio_threshold_default,
    ollama_api_base_url_default,
    ollama_model_default,
    stt_base_url_default,
    tts_api_base_url_default,
    tts_model_default,
    tts_provider_default,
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
DIRECTORY_RUN = "a folder of files is not one book, so it has no Library item"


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
    """Who speaks the audio, through which endpoint, in which language."""

    voice: str
    tts_provider: str
    voice_model: Optional[str] = None
    # Where the "kokoro" provider's speech requests go. Every other provider
    # reaches its own service and ignores this.
    tts_api_base_url: str = field(default_factory=tts_api_base_url_default)
    # What the run asked for; None means "detect it from the source".
    language: Optional[str] = None
    translate: Optional[str] = None


@dataclass(frozen=True)
class Scripting:
    """How the narration Script is made from the book's text."""

    task: str = "audiobook"
    prompt_file: Optional[Path] = None
    llm_base_url: str = field(default_factory=ollama_api_base_url_default)
    llm_model: str = field(default_factory=ollama_model_default)
    save_text: bool = True


@dataclass(frozen=True)
class Scope:
    """Which chapters of the book the run covers."""

    # 1-based chapter numbers (``--chapters``); None narrates every chapter.
    chapter_selection: Optional[tuple[int, ...]] = None
    max_chapters: Optional[int] = None


@dataclass(frozen=True)
class Checks:
    """What the run verifies, how strictly, and whether it stops to ask."""

    use_graph: bool = False
    fidelity_check: bool = False
    warn_stop: bool = False
    # Ask before narrating. The CLI flag is the negative (``--confirm/-y``
    # skips the question), inverted once, in for_book.
    confirm: bool = True
    # Where the fidelity check transcribes its sample windows.
    stt_base_url: str = field(default_factory=stt_base_url_default)
    # How much of a chapter's text may be mojibake, and how much may be
    # non-alphanumeric, before the extraction counts as garbage.
    mojibake_threshold: float = field(default_factory=mojibake_threshold_default)
    nonword_ratio_threshold: float = field(
        default_factory=nonword_ratio_threshold_default
    )


@dataclass(frozen=True)
class RunSettings:
    """One run's settings, built once at the entry point and never mutated."""

    source: Path
    work_dir: Path
    narration: Narration
    scripting: Scripting = field(default_factory=Scripting)
    scope: Scope = Scope()
    delivery: Delivery = NoDelivery(NOT_CONFIGURED)
    mode: Mode = "full"
    checks: Checks = field(default_factory=Checks)
    # Whether Metadata enrichment may spend catalogue and LLM calls on this
    # run. None means "follow the delivery", which is the default: a run that
    # publishes an item has somewhere to put the fields, a run that does not
    # usually wants neither the spend nor the wait. A run that says so either
    # way is obeyed (``--enrich``/``--no-enrich``).
    enrich_metadata: Optional[bool] = None
    # Longest single M4B this run writes, in hours; longer books become
    # ordered Parts.
    max_part_hours: float = MAX_PART_HOURS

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

    @property
    def enriches(self) -> bool:
        """Whether Metadata enrichment may run for this run.

        The run's own answer when it gave one, and otherwise the delivery's:
        a run that publishes fills the item's empty fields, a run that keeps
        its audio in the work folder spends nothing on them. The global kill
        switch (``AUDIFY_METADATA_LOOKUP``) is a property of the machine, not
        of the run, so it is read where the catalogues are.
        """
        if self.enrich_metadata is None:
            return self.publishes
        return self.enrich_metadata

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
        :meth:`from_options` names them. The two parameters spelled
        out here are the ones the command line words differently:
        ``--confirm/-y`` skips the question, so it is the negative of the
        ``confirm`` setting, and ``--graph`` chooses the pipeline rather than
        anything the creator is built with.

        This is also the one entry point that falls back to the configured
        Library root (``AUDIFY_LIBRARY_ROOT``): the person typing the command
        owns the machine the variable is set on. A request arriving over the
        network does not, so it states its root or publishes nothing.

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
        settings = cls.from_options(
            source_path,
            # The flag says "skip the question"; the run setting says "ask".
            # Inverted here and nowhere else.
            confirm=not skip_confirmation,
            # The command line's default root, read once, here.
            library_root=resolve_library_root(keywords.pop("library_root", None)),
            **keywords,
        )
        return replace(settings, checks=replace(settings.checks, use_graph=use_graph))

    @classmethod
    def for_directory(
        cls,
        source: str | Path,
        *,
        skip_confirmation: bool = False,
        **keywords: Any,
    ) -> "RunSettings":
        """Settings for a folder of files narrated as one audiobook.

        The same door as :meth:`for_book`, with the one rule a folder adds: a
        folder of mixed files has no Book key, so it has no Library item
        identity and Re-publish could never find one. Neither the directory
        run nor the per file runs inside it deliver anything, whatever
        Library root is configured; the finished audio stays in the work
        folder, tagged with the folder's name so a player orders its Parts.
        """
        settings = cls.for_book(
            source, skip_confirmation=skip_confirmation, **keywords
        )
        return replace(settings, delivery=NoDelivery(DIRECTORY_RUN))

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
        settings the form does not offer keep their defaults, and the Library
        root is one the request must name: an upload publishes into the
        library only where it says, never into the root the server happens to
        have configured, because anyone who can reach the API could otherwise
        write there.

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
        settings = cls.from_options(
            source_path,
            work_dir=work_dir,
            # The form's own voice default, which is not the command line's.
            voice=voice,
            confirm=False,
            **keywords,
        )
        return replace(settings, checks=replace(settings.checks, use_graph=use_graph))

    @classmethod
    def from_options(
        cls,
        source: str | Path,
        *,
        work_dir: Optional[str | Path] = None,
        language: Optional[str] = None,
        voice: str = CLI_DEFAULT_VOICE,
        voice_model: Optional[str] = None,
        tts_api_base_url: Optional[str] = None,
        tts_provider: Optional[str] = None,
        translate: Optional[str] = None,
        task: Optional[str] = None,
        prompt_file: Optional[str | Path] = None,
        llm_base_url: Optional[str] = None,
        llm_model: Optional[str] = None,
        save_text: bool = True,
        mode: str = "full",
        chapter_selection: Optional[list[int]] = None,
        max_chapters: Optional[int] = None,
        confirm: bool = True,
        warn_stop: bool = False,
        fidelity_check: bool = False,
        stt_base_url: Optional[str] = None,
        mojibake_threshold: Optional[float] = None,
        nonword_ratio_threshold: Optional[float] = None,
        max_part_hours: float = MAX_PART_HOURS,
        library_root: Optional[str | Path] = None,
        replace_item: bool = False,
        enrich: Optional[bool] = None,
    ) -> "RunSettings":
        """Settings named one option at a time, with the defaults filled in.

        This is the defaults table: one keyword per setting, the value every
        entry point starts from and the only place a default is written down.
        It applies the invariants only; the rules that belong to an entry
        point are checked by that entry point's adapter, which is why
        :meth:`for_book` and :meth:`for_upload` call this and add their own.
        ``confirm`` here means "ask", not "skip the question" as the command
        line flag does.
        """
        return cls(
            source=Path(source),
            work_dir=_resolve_work_dir(work_dir),
            narration=Narration(
                voice=voice,
                tts_provider=tts_provider or tts_provider_default(),
                voice_model=voice_model or tts_model_default(),
                tts_api_base_url=tts_api_base_url or tts_api_base_url_default(),
                language=language,
                translate=translate,
            ),
            scripting=Scripting(
                task=task or "audiobook",
                prompt_file=Path(prompt_file) if prompt_file else None,
                llm_base_url=llm_base_url or ollama_api_base_url_default(),
                llm_model=llm_model or ollama_model_default(),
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
            enrich_metadata=enrich,
            checks=Checks(
                fidelity_check=fidelity_check,
                warn_stop=warn_stop,
                confirm=confirm,
                stt_base_url=stt_base_url or stt_base_url_default(),
                mojibake_threshold=(
                    mojibake_threshold
                    if mojibake_threshold is not None
                    else mojibake_threshold_default()
                ),
                nonword_ratio_threshold=(
                    nonword_ratio_threshold
                    if nonword_ratio_threshold is not None
                    else nonword_ratio_threshold_default()
                ),
            ),
            max_part_hours=max_part_hours,
        )

    def inner_run(self, *, source: str | Path, work_dir: str | Path) -> "RunSettings":
        """Settings for one file of a directory run.

        The narration, the Script task and the mode are the directory run's;
        the scope is the whole file, nothing is asked at a terminal, and no
        quality check of the directory run applies to a single file.

        It delivers nothing. One file of a folder is a chapter of the
        directory run's audio, not a book of its own, so publishing it would
        put half finished items in the library beside the audio nobody asked
        for; the directory run's own output has no Library identity either
        (:meth:`for_directory`).
        """
        return replace(
            self,
            source=Path(source),
            work_dir=Path(work_dir).resolve(),
            scope=Scope(),
            delivery=NoDelivery(INNER_RUN),
            # The thresholds and the services are the directory run's; what
            # it verifies about the whole directory is not asked of one file.
            checks=replace(
                self.checks,
                use_graph=False,
                fidelity_check=False,
                warn_stop=False,
                confirm=False,
            ),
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
    """Publish into the given Library root, or publish nothing.

    Nothing here reads the environment: a settings value either names a
    Library root because its entry point was given one, or it says it has
    none, and nothing downstream falls back to a variable. Which entry point
    may take the configured root as its default is that entry point's rule
    (:meth:`RunSettings.for_book`), because a caller who cannot see the
    server's environment cannot mean it.
    """
    if not library_root:
        return NoDelivery(NOT_CONFIGURED)
    root = Path(library_root).expanduser().resolve()
    return PublishTo(library_root=root, replace_item=replace_item)
