"""A chapter title is narrated once, even when the text repeats it (#82).

Every episode opens with its chapter title spoken aloud, so a chapter whose
text begins with that same heading used to be heard twice: once from the
announcement and once as the narration's first sentence. These tests drive the
real synthesizers and assert on what the TTS provider was asked to say, which
is what the listener hears.
"""

from pathlib import Path

from audify.text_to_speech import EpubSynthesizer
from tests.fixtures.audio import RecordingTTS
from tests.fixtures.books import Chapter, make_epub
from tests.fixtures.capabilities import needs_ffmpeg
from tests.fixtures.creators import make_creator

GRIN = "One: A Grin Without a Cat"
GRIN_BODY = (
    "The photographs come in a bright bundle. They are glossy and cold, "
    "and nobody in them is smiling at the camera."
)
CJK_TITLE = "第一章 中美经贸关系的变局与重构"
CJK_BODY = (
    "2008年全球金融危机以来，中美经贸关系进入了一个新的阶段，"
    "双方的博弈从贸易领域延伸到技术与金融领域。"
)


@needs_ffmpeg
class TestEpisodeTitleIsSpokenOnce:
    """``AudiobookCreator.synthesize_episode``: every task, every mode.

    The legacy chapter loop, the QA graph's synthesize node and a directory
    run all narrate through this one method, so they share its behaviour.
    """

    def _creator(self, tmp_path: Path, tts: RecordingTTS, **overrides):
        return make_creator(tmp_path, tts_config=tts, **overrides)

    def test_a_heading_that_repeats_the_title_is_not_narrated(self, tmp_path):
        tts = RecordingTTS()
        creator = self._creator(tmp_path, tts)

        creator.synthesize_episode(
            f"ONE: A Grin Without a Cat\n\n{GRIN_BODY}", 1, title=GRIN
        )

        assert f"{GRIN}." in tts.texts  # the announcement was spoken
        assert tts.spoken.lower().count("grin without a cat") == 1
        assert "The photographs come in a bright bundle." in tts.spoken

    def test_a_cjk_heading_whose_spacing_differs_is_not_narrated(self, tmp_path):
        tts = RecordingTTS()
        creator = self._creator(tmp_path, tts, language="zh")

        creator.synthesize_episode(
            f"第一章中美经贸关系的变局与重构 {CJK_BODY}", 1, title=CJK_TITLE
        )

        assert f"{CJK_TITLE}." in tts.texts
        assert tts.spoken.count("中美经贸关系的变局与重构") == 1
        assert tts.texts[0].startswith("2008年全球金融危机")

    def test_a_script_that_does_not_open_with_its_title_keeps_every_word(
        self, tmp_path
    ):
        tts = RecordingTTS()
        creator = self._creator(tmp_path, tts)

        creator.synthesize_episode(GRIN_BODY, 1, title=GRIN)

        assert f"{GRIN}." in tts.texts
        assert tts.texts[0].startswith("The photographs come in a bright bundle.")
        assert "nobody in them is smiling at the camera." in tts.spoken

    def test_a_title_that_only_appears_later_is_still_narrated(self, tmp_path):
        tts = RecordingTTS()
        creator = self._creator(tmp_path, tts)

        creator.synthesize_episode(
            f"{GRIN_BODY} One: A Grin Without a Cat closes the set.",
            1,
            title=GRIN,
        )

        assert tts.spoken.lower().count("grin without a cat") == 2

    def test_without_an_announcement_the_heading_is_still_narrated(self, tmp_path):
        tts = RecordingTTS()
        creator = self._creator(tmp_path, tts)

        creator.synthesize_episode(
            f"ONE: A Grin Without a Cat\n\n{GRIN_BODY}", 1, title=None
        )

        assert tts.spoken.lower().count("grin without a cat") == 1
        assert tts.texts[0].startswith("ONE: A Grin Without a Cat")


@needs_ffmpeg
class TestEpubChapterTitleIsSpokenOnce:
    """``EpubSynthesizer.synthesize_chapter`` announces the same way."""

    def _synthesizer(self, tmp_path: Path, heading: str, body: str):
        source = make_epub(
            tmp_path / "book.epub",
            title="Hyperpolitics",
            language="en",
            authors=["Test Author"],
            chapters=[
                Chapter(
                    title=GRIN,
                    content=f"<h1>{heading}</h1><p>{body}</p>",
                    file_name="one.xhtml",
                )
            ],
        )
        return EpubSynthesizer(path=source, output_dir=tmp_path / "out")

    def test_a_heading_that_repeats_the_title_is_not_narrated(self, tmp_path):
        synthesizer = self._synthesizer(
            tmp_path, "ONE: A GRIN WITHOUT A CAT", GRIN_BODY
        )
        tts = RecordingTTS()
        synthesizer._tts_config = tts

        synthesizer.synthesize_chapter(synthesizer.reader.get_chapters()[0], 1)

        assert tts.spoken.lower().count("grin without a cat") == 1
        assert "The photographs come in a bright bundle." in tts.spoken
