"""What a PDF run assembles, and what it narrates.

Issue #100: a full mode PDF run synthesised its single episode and stopped,
so no M4B was assembled and, because publishing sits in the tail of
``create_m4b``, nothing reached the Library. The same run also read out the
figure captions and the whole bibliography, because ``PdfReader`` collapsed
every newline before the audiobook cleaning ran and the rules that strip a
figure label or truncate a reference block match on lines.
"""

import inspect
import re
from pathlib import Path
from typing import Any, Optional

from audify.audiobook_creator import (
    AudiobookCreator,
    AudiobookPdfCreator,
    clean_text_for_audiobook,
)
from audify.library.publish import MANIFEST
from audify.readers.pdf import PdfReader
from audify.utils.api_config import TTSAPIConfig
from audify.utils.text import (
    clean_text,
    clean_text_preserving_lines,
    collapse_paragraph_whitespace,
    collapse_whitespace,
)
from tests.fixtures.audio import wav_bytes
from tests.fixtures.books import write_pdf
from tests.fixtures.capabilities import needs_ffmpeg
from tests.fixtures.creators import make_creator

# A page as pypdf extracts it: one line per line of the page, a figure
# caption on its own line and a reference list under its heading.
PAGE = [
    "Intro line of real prose that the listener came for.",
    "Figure 1: A chart of things nobody wants read aloud.",
    "More prose continuing the argument of the chapter.",
    "References",
    "Smith, J. 2020. Some paper title.",
    "Jones, A. 2019. Another paper title.",
]


class _RecordingTTS(TTSAPIConfig):
    """A speech provider that records what it is asked to say.

    It writes real WAV bytes as well: the episode is converted and
    assembled by FFmpeg afterwards, which an empty file does not survive.
    """

    def __init__(self) -> None:
        super().__init__(voice="Zoey", language="en")
        self.texts: list[str] = []

    def synthesize(self, text: str, output_path: Path) -> bool:
        self.texts.append(text)
        Path(output_path).write_bytes(wav_bytes())
        return True

    def get_available_voices(self) -> list[str]:
        return ["Zoey"]

    def is_available(self) -> bool:
        return True

    @property
    def provider_name(self) -> str:
        return "kokoro"


def _pdf_creator(
    tmp_path: Path,
    tts: Optional[_RecordingTTS] = None,
    lines: list[str] = PAGE,
    **overrides: Any,
) -> AudiobookPdfCreator:
    """A full mode PDF run over a real PDF, with its speech recorded."""
    pdf = write_pdf(tmp_path / "book.pdf", lines)
    return make_creator(
        tmp_path,
        cls=AudiobookPdfCreator,
        source=pdf,
        task="direct",
        tts_config=tts or _RecordingTTS(),
        **overrides,
    )


@needs_ffmpeg
def test_a_full_pdf_run_assembles_an_m4b_and_publishes_it(tmp_path: Path) -> None:
    """The artifacts an EPUB run produces, for the same run over a PDF."""
    library = tmp_path / "library"
    creator = _pdf_creator(tmp_path, library_root=library, enrich=False)

    episodes = creator.create_audiobook_series()

    assert episodes, "the run synthesised no episode at all"
    assert [p.name for p in creator.audiobook_path.glob("*.m4b")] == ["book.m4b"]
    assert creator.m4b_outputs == [creator.audiobook_path / "book.m4b"]
    assert [p.parent.name for p in library.rglob(MANIFEST)] == ["Book"]


@needs_ffmpeg
def test_the_narration_speaks_neither_a_figure_caption_nor_the_references(
    tmp_path: Path,
) -> None:
    """Asserted on what the speech provider was asked to say."""
    tts = _RecordingTTS()
    creator = _pdf_creator(tmp_path, tts)

    creator.create_audiobook_series()

    spoken = " ".join(tts.texts)
    assert "Intro line of real prose" in spoken
    assert "More prose continuing the argument" in spoken
    assert "Figure 1" not in spoken
    assert "Smith" not in spoken
    assert "Jones" not in spoken


def test_the_pdf_reader_keeps_the_lines_the_cleaning_rules_match_on(
    tmp_path: Path,
) -> None:
    """The reader normalises each line and leaves the line structure alone."""
    reader = PdfReader(write_pdf(tmp_path / "book.pdf", PAGE))

    assert reader.cleaned_text.splitlines() == PAGE


def test_the_cleaning_stages_give_the_same_narration_text_in_either_order(
    tmp_path: Path,
) -> None:
    """The reader's cleaning must not decide what the audiobook cleaning sees.

    Collapsing the whitespace first is what used to hide the figure caption
    and the reference block from the rules that strip them.
    """
    raw = "\n".join(PAGE)

    through_the_reader = clean_text_for_audiobook(clean_text_preserving_lines(raw))

    assert through_the_reader == clean_text_for_audiobook(raw)
    assert "Figure 1" not in through_the_reader
    assert "Smith" not in through_the_reader
    assert through_the_reader.startswith("Intro line of real prose")


def test_whitespace_is_collapsed_in_one_place_on_the_narration_path() -> None:
    """One function collapses whitespace; the rest of the path delegates.

    The audiobook cleaning rules match on lines and the LLM chunker splits
    on blank lines, so any second collapse on the way to the synthesiser
    silently disables one of them.
    """
    # A stage collapses whitespace when it substitutes a whitespace run with
    # a single space, whether the pattern is written in place or compiled.
    collapsing = re.compile(r'\.sub\(\s*(?:r?"[^"]*(?:\\s| )\+[^"]*",\s*)?" "')
    stages: dict[str, Any] = {
        "collapse_whitespace": collapse_whitespace,
        "collapse_paragraph_whitespace": collapse_paragraph_whitespace,
        "clean_text": clean_text,
        "clean_text_preserving_lines": clean_text_preserving_lines,
        "clean_text_for_audiobook": clean_text_for_audiobook,
        "PdfReader.__init__": PdfReader.__init__,
        "_clean_text_for_audiobook": AudiobookCreator._clean_text_for_audiobook,
    }

    collapsers = [
        name
        for name, stage in stages.items()
        if collapsing.search(inspect.getsource(stage))
    ]

    assert collapsers == ["collapse_whitespace"]
