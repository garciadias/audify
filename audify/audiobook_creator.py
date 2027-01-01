import json
import os
import re
from pathlib import Path
from typing import Any, List, Optional, Union

from bs4 import BeautifulSoup
from ebooklib import epub
from pydub import AudioSegment
from rich.progress import track

from audify.library.assembly import (
    AssemblyRequest,
    Track,
    assemble_audio,
    chapter_marks,
    episode_tracks,
    folder_tags,
    missing_episode_numbers,
)
from audify.library.catalogue import default_catalogues, lookup_enabled
from audify.library.identity import (
    book_key_from_epub,
    book_key_from_text,
    epub_spine_text,
)
from audify.library.inference import Generate
from audify.library.metadata import (
    BookMetadata,
    narrator_label,
    work_folder_name,
)
from audify.library.publish import (
    ChapterMark,
    PublishAction,
    PublishPlan,
    PublishRequest,
    apply_publish,
    describe_missing_episodes,
    plan_publish,
)
from audify.library.rendition import (
    Rendition,
    apply_rendition,
    translation_target,
)
from audify.library.resolve import (
    BookSource,
    Enrichment,
    resolve_book_metadata,
)
from audify.library.translation import (
    TitleTranslator,
    translate_metadata,
    translation_cache_path,
)
from audify.readers.ebook import EpubReader
from audify.readers.pdf import PdfReader
from audify.run_settings import PublishTo, RunSettings
from audify.text_to_speech import BaseSynthesizer, TTSSynthesisError
from audify.translate import translate_sentence, translate_text
from audify.utils.api_config import (
    CommercialAPIConfig,
    KokoroTTSConfig,
    LLMAuthenticationError,
    OllamaAPIConfig,
    TTSAPIConfig,
)
from audify.utils.audio import AudioProcessor
from audify.utils.chapter_selection import (
    filter_chapters,
    kept_chapter_numbers,
    label_titles_with_book_numbers,
    selection_folder_suffix,
    selection_label,
)
from audify.utils.constants import (
    CHAPTER_TITLE_PAUSE_MS,
    ollama_api_base_url_default,
    ollama_model_default,
    tts_provider_default,
)
from audify.utils.logging_utils import get_logger
from audify.utils.progress import ProgressIndicator
from audify.utils.prompts import AUDIOBOOK_PROMPT
from audify.utils.text import (
    break_text_into_sentences,
    clean_text,
    collapse_paragraph_whitespace,
)
from audify.verification_integration import (
    check_chapter_during_synthesis,
    verify_complete_audiobook,
)

_DEFAULT_LLM_PARAMS: dict[str, Any] = {
    "num_ctx": 8 * 4096,
    "temperature": 0.8,
    "top_p": 0.9,
    "repeat_penalty": 1.05,
    "seed": 428798,
    "top_k": 60,
    "num_predict": 4096,
}

# Maximum words per chunk sent to the LLM.  At ~4 chars/token and a 4096-token
# output limit, ~3 277 words of audiobook prose fit in one response.  Using
# 2 500 words per input chunk gives the LLM comfortable headroom to expand the
# prose without hitting the output cap.
_MAX_WORDS_PER_LLM_CHUNK = 2500

# Below this many words the creator treats a chapter's own text as too thin
# to be worth a generated script: it warns, narrates the cleaned text as it
# stands, and marks the chapter SHORT in the word-count table. The QA graph
# has a threshold of its own for a different question: its
# SCRIPT_VALIDITY_MIN_WORDS, in audify/qa/nodes/script_validity.py, decides
# whether a generated script is worth an LLM validity call. Same number
# today, two knobs on purpose, so tuning LLM spend does not change which
# chapters are warned about.
_MIN_CHAPTER_WORDS = 200

logger = get_logger(__name__)


def _env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean flag from environment variables."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def clean_text_for_audiobook(text: str) -> str:
    """Remove references, citations, and academic formatting from text."""
    text = str(text)
    if re.search(r"<[^>]+>", text):
        text = BeautifulSoup(text, "html.parser").get_text()

    # Remove standalone footnote/endnote markers like [1], [2,3], [4-6]
    # but NOT brackets used as part of the text.
    text = re.sub(r"\[\d+(?:[,\-\s]\d+)*\]", "", text)

    # Remove specific citation patterns: (Author, YYYY) or (Author et al., YYYY)
    # This is more targeted than removing ALL parenthetical with 4 digits.
    text = re.sub(r"\([A-Z][a-z]+(?:\.?\s+(?:et\s+al\.?)?)?,?\s*\d{4}[^)]*\)", "", text)
    # Remove inline "Author et al. (YYYY)" citations (year in parens)
    text = re.sub(r"\b[A-Z][a-z]+\s+et\s+al\.\s*\(\d{4}\)", "", text)
    # Remove collation: (pp. 12-34) or (p. 5)
    text = re.sub(r"\(pp?\.\s*\d+(?:\-\d+)?\)", "", text)

    text = re.sub(r"doi:\s*[\d\.\w/\-]+", "", text)
    text = re.sub(r"http[s]?://[\w\.\-/\?\=&%]+", "", text)
    text = re.sub(r"www\.[\w\.\-/\?\=&%]+", "", text)

    # Only strip trailing section headers when they're clearly the START
    # of a reference block (not mid-text). Use a conservative approach that
    # requires the heading to be on its own line followed by list-like content.
    # The patterns read the newline that ends the last entry as well, so a
    # text whose last line is unterminated gets one; the collapse at the end
    # strips whatever this adds.
    if not text.endswith("\n"):
        text += "\n"
    for pattern in [
        r"(?i)\nreferences?\s*:?\s*\n(?!\s*$)(?:.{0,200}?\n){0,3}(?=(?:\n|$))",
        r"(?i)\nbibliography\s*:?\s*\n(?!\s*$)(?:.{0,200}?\n){0,3}(?=(?:\n|$))",
        r"(?i)\n(?:works?\s+)?cited\s*:?\s*\n(?!\s*$)(?:.{0,200}?\n){0,3}(?=(?:\n|$))",
    ]:
        text = re.sub(
            pattern, "\n[Reference section starts here]", text, flags=re.DOTALL
        )

    # Remove "Figure 1:" or "Table 3" labels when they appear at line start
    # (not in running text)
    # Remove figure/table labels at start of lines (with optional indent)
    text = re.sub(r"(?mi)^\s*(?:figure|fig|table|tab)\s*\.?\s*\d+[\s.:\-].*", "", text)

    # The collapse comes last and keeps the paragraph breaks: every rule
    # above matches on lines, and the LLM chunker splits the cleaned text on
    # the blank lines between paragraphs.
    return collapse_paragraph_whitespace(text)


class LLMClient:
    """Client for interacting with LLM services (Ollama or commercial APIs)."""

    def __init__(
        self, base_url: Optional[str] = None, model: Optional[str] = None
    ):
        """Initialize LLM client.

        Args:
            base_url: Base URL for Ollama API (ignored for commercial APIs)
            model: Model name. Use 'api:model_name' for commercial APIs
                (e.g., 'api:deepseek/deepseek-chat')

        Both default to the configured Ollama endpoint and model, read now
        rather than when this module was imported.
        """
        base_url = base_url or ollama_api_base_url_default()
        model = model or ollama_model_default()
        self.model_string = model  # Keep original for passing to translate
        self.base_url = base_url
        # Check if using commercial API (format: api:model_name)
        if model.startswith("api:"):
            self.is_commercial = True
            actual_model = model[4:]  # Remove 'api:' prefix
            self.config: Union[OllamaAPIConfig, CommercialAPIConfig] = (
                CommercialAPIConfig(model=actual_model)
            )
            logger.info(f"Using commercial API with model: {actual_model}")
        else:
            self.is_commercial = False
            self.config = OllamaAPIConfig(base_url=base_url, model=model)
            logger.info(f"Using Ollama with model: {model}")

    def generate_script(
        self,
        text: str,
        prompt: str,
        language: Optional[str] = None,
        **llm_params,
    ) -> str:
        """Generate a script from text using a custom prompt and LLM.

        Args:
            text: The source text to transform.
            prompt: The system prompt/instructions for the LLM.
            language: Target language code. If not "en", prompt is translated.
            **llm_params: Override default LLM parameters (temperature, top_p, etc.).

        Returns:
            The generated script text, or an error message on failure.
        """
        # Merge default params with overrides
        params: dict[str, Any] = dict(_DEFAULT_LLM_PARAMS)
        params.update(llm_params)

        system_prompt = prompt

        try:
            # Prepare system prompt (translate if needed).
            # Cache the result so repeated calls with the same prompt+language
            # (e.g. when processing multiple chunks of a long chapter) only
            # incur one translation request.
            if language and language != "en":
                cache_key = (prompt, language)
                if not hasattr(self, "_prompt_translation_cache"):
                    self._prompt_translation_cache: dict = {}
                if cache_key not in self._prompt_translation_cache:
                    self._prompt_translation_cache[cache_key] = translate_sentence(
                        prompt,
                        model=self.model_string,
                        src_lang="en",
                        tgt_lang=language,
                        base_url=self.base_url,
                    )
                system_prompt = self._prompt_translation_cache[cache_key]
            if self.is_commercial:
                logger.info(f"Sending request to commercial API: {self.config.model}")
            else:
                logger.info(f"Sending request to LLM at {self.config.base_url}")

            response = self.config.generate(
                system_prompt=system_prompt,
                user_prompt=text,
                **params,
            )

            # Clean the response
            if response:
                # if it is a reasoning model, eliminate the reasoning steps
                if "think" in response.lower():
                    return clean_text(response.split("</think>")[-1].strip())
                return clean_text(response.strip())
            else:
                logger.error("Empty response from LLM")
                return "Error: Unable to generate script for this content."

        except LLMAuthenticationError:
            # Fatal for the whole run: never save the error as a script.
            raise
        except Exception as e:
            logger.error(f"Error communicating with LLM: {e}")
            if "connection" in str(e).lower():
                if self.is_commercial:
                    return (
                        "Error: Could not connect to commercial API. "
                        "Please check your API key and internet connection."
                    )
                else:
                    return (
                        "Error: Could not connect to local LLM server. "
                        f"Please ensure Ollama is running at {self.config.base_url}."
                    )
            elif "timeout" in str(e).lower():
                return "Error: Request to LLM timed out. Content might be too long."
            elif "api" in str(e).lower() and "key" in str(e).lower():
                return (
                    "Error: API key issue. Please ensure your API key is "
                    "properly configured in the .keys file or environment "
                    "variables."
                )
            else:
                return f"Error: Failed to generate script due to: {str(e)}"

    def generate_audiobook_script(
        self, chapter_text: str, language: Optional[str]
    ) -> str:
        """Generate audiobook script from chapter text using LLM.

        Backward-compatible wrapper around generate_script() using
        the default AUDIOBOOK_PROMPT.
        """
        return self.generate_script(
            text=chapter_text, prompt=AUDIOBOOK_PROMPT, language=language
        )


def metadata_generator(client: LLMClient) -> Generate:
    """The LLM call rung 2 of Metadata enrichment makes, through *client*.

    The provider configuration is asked directly rather than through
    ``generate_script``, whose text cleaning would mangle the JSON reply.
    Built here, once, so a run and an adoption infer the same way.
    """

    def generate(system_prompt: str, user_prompt: str) -> str:
        return client.config.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            **_DEFAULT_LLM_PARAMS,
        )

    return generate


def verify_tts_ready(
    tts_config: TTSAPIConfig, tts_provider: str, task_name: Optional[str]
) -> None:
    """Check that *tts_config* can synthesize before any chapter is processed.

    Every provider must answer its availability check. The Kokoro-compatible
    API must also synthesize one short sentence with the configured model and
    voice. Audiobooks (``task_name == "audiobook"``) raise ``RuntimeError`` on
    a failure; other tasks log a warning unless
    ``AUDIFY_STRICT_TTS_PREFLIGHT`` is set.
    """
    logger.info(f"Verifying TTS provider '{tts_provider}' availability...")

    if not tts_config.is_available():
        error_msg = (
            f"TTS provider '{tts_provider}' is not available. "
            f"Cannot proceed with audiobook synthesis. "
        )

        # Add provider-specific debugging info
        base_url = getattr(tts_config, "base_url", None)
        if base_url:
            error_msg += f"Configured API URL: {base_url}. "

        error_msg += (
            "Please verify:\n"
            "  1. TTS service is running and accessible\n"
            "  2. Environment variables are correctly set"
            " (TTS provider URL, etc.)\n"
            "  3. Network connectivity to the TTS API"
            " endpoint\n"
            "  4. API credentials if required\n"
        )

        # Add provider-specific guidance
        if tts_provider == "kokoro":
            error_msg += (
                "\nFor Kokoro TTS:\n"
                "  • Ensure Kokoro service is running\n"
                "  • Verify TTS_API_URL is set correctly\n"
            )

        # For audiobook task, fail fast by default; for other tasks,
        # respect env flag
        strict_preflight = task_name == "audiobook" or _env_flag(
            "AUDIFY_STRICT_TTS_PREFLIGHT", default=False
        )
        if strict_preflight:
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        logger.warning(
            error_msg
            + "Continuing anyway (set AUDIFY_STRICT_TTS_PREFLIGHT=1 to fail "
            "fast, or AUDIFY_SKIP_TTS_PREFLIGHT=1 to skip checks entirely)."
        )
        return

    # Reachable is not the same as able to speak: Ollama answers its
    # model list whatever the model or voice. One short synthesis through
    # the Kokoro-compatible API catches a wrong TTS_MODEL or voice before
    # the LLM processes the whole book. Other providers bill per request,
    # so they are not probed.
    if isinstance(tts_config, KokoroTTSConfig):
        problem = tts_config.probe_speech()
        if problem:
            error_msg = (
                f"TTS provider '{tts_provider}' is reachable but cannot "
                f"synthesize: {problem}. Check TTS_MODEL (--voice-model) "
                "and the voice (--voice) against what the server offers."
            )
            strict_preflight = task_name == "audiobook" or _env_flag(
                "AUDIFY_STRICT_TTS_PREFLIGHT", default=False
            )
            if strict_preflight:
                logger.error(error_msg)
                raise RuntimeError(error_msg)
            logger.warning(error_msg + " Continuing anyway.")
            return

    logger.info(f"✓ TTS provider '{tts_provider}' is available and ready")


class AudiobookCreator(BaseSynthesizer):
    """Creates audiobooks from ebook content using LLM and TTS."""

    # Class-level default so tests that bypass __init__ still have a valid mode.
    mode: str = "full"
    library_root: Optional[Path] = None
    # Translates the title and chapter titles of a Translated rendition;
    # None when the run is not translated (set by _build_book_metadata).
    title_translator: Optional[TitleTranslator] = None

    def __init_progress(self) -> None:
        """Initialize progress indicator if not already done."""
        if not hasattr(self, "_progress"):
            self._progress = ProgressIndicator()

    @property
    def progress(self) -> ProgressIndicator:
        """Lazy-initialized progress indicator."""
        self.__init_progress()
        return self._progress

    @progress.setter
    def progress(self, value: ProgressIndicator) -> None:
        """Set progress indicator."""
        self._progress = value

    def __init__(
        self,
        *,
        settings: RunSettings,
        llm_config: Optional[Union[OllamaAPIConfig, CommercialAPIConfig]] = None,
    ):
        """Build a creator from one settings value.

        Args:
            settings: everything this run was asked to do
                (:class:`~audify.run_settings.RunSettings`), built once at the
                entry point. It names the source file, so nothing else about
                the run is passed here.
            llm_config: a ready-made LLM configuration, used instead of
                building one from the Script's model name. It is a
                collaborator rather than a setting, so it is not part of
                *settings*.

        Raises:
            ValueError: the source is neither an EPUB nor a PDF, or its
                language is neither given nor detectable.
        """
        self.reader: Union[EpubReader, PdfReader]
        # The reader is built with the Script's LLM, before the rest of the
        # settings are read.
        llm_base_url = settings.scripting.llm_base_url
        llm_model = settings.scripting.llm_model
        file_path = Path(settings.source)
        if llm_config is None and llm_model:
            if llm_model.startswith("api:"):
                llm_config = CommercialAPIConfig(model=llm_model[4:])
            else:
                llm_config = OllamaAPIConfig(base_url=llm_base_url, model=llm_model)
        if file_path.suffix.lower() == ".epub":
            self.reader = EpubReader(file_path, llm_config=llm_config)
            detected_language = self.reader.get_language()
            self.title = self.reader.title
        elif file_path.suffix.lower() == ".pdf":
            self.reader = PdfReader(file_path)
            detected_language = "en"
            self.title = file_path.stem
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        self.settings = settings
        self.mode = settings.mode

        self.language = settings.narration.language or detected_language
        self.resolved_language = self.language
        if not self.language:
            raise ValueError(
                "Language must be provided or detectable from the file metadata."
            )
        # The one answer to "is this run translated", decided here, from what
        # the run was asked for: the language it reads the book in and the
        # language it was asked to speak. Narration, the titles, the Library
        # item's language and its identity all read this one value, so an
        # ebook that declares a language its text is not in cannot make them
        # disagree (issue #91 was one half of that disagreement).
        translate = translation_target(
            settings.narration.translate, self.language
        )
        if settings.narration.translate and translate is None:
            logger.info(
                f"Not translating: this run reads and speaks "
                f"{self.language}."
            )

        self.output_base_dir = settings.work_dir
        if not self.output_base_dir.exists():
            self.output_base_dir.mkdir(parents=True, exist_ok=True)
        delivery = settings.delivery
        self.library_root = (
            delivery.library_root if isinstance(delivery, PublishTo) else None
        )
        # Re-publish over a Library item made from other chapters.
        self.replace_item = (
            delivery.replace_item if isinstance(delivery, PublishTo) else False
        )

        self.file_name = Path(work_folder_name(self.title, file_path))
        # 1-based chapter numbers to narrate (from --chapters); None means all.
        # Set before the paths: a selection gets its own output folder.
        self.chapter_selection = (
            list(settings.scope.chapter_selection)
            if settings.scope.chapter_selection
            else None
        )
        # The book's chapter number of each episode, set when chapters are
        # filtered; used to label the table of contents.
        self.source_chapter_numbers: Optional[List[int]] = None
        self._setup_paths(self.file_name)

        self.llm_client = LLMClient(llm_base_url, llm_model)
        self.llm_model = llm_model
        self.llm_base_url = llm_base_url
        self.max_chapters = settings.scope.max_chapters
        self.confirm = settings.checks.confirm
        self.warn_stop = settings.checks.warn_stop
        # Cycle-3 boundary-sampling fidelity check (issue #38). Opt-in: requires
        # the docker-compose STT service. ``stt_client`` may be injected for
        # tests; when None the fidelity node builds a WhisperSTTClient from env.
        self.fidelity_check = settings.checks.fidelity_check
        self.stt_client: Optional[object] = None
        self.progress = ProgressIndicator()

        # Resolve task prompt and LLM parameters
        self.task_name = settings.scripting.task
        self._prompt_file = settings.scripting.prompt_file
        self._requires_llm = True
        self._resolve_task_prompt()

        # For audiobook task, always save scripts to enable resumability
        save_text = settings.scripting.save_text
        if self.task_name == "audiobook" and not save_text:
            logger.info(
                "Overriding save_text to True for audiobook task "
                "to enable resumability"
            )
            save_text = True

        super().__init__(
            path=file_path,
            language=self.language,
            voice=settings.narration.voice,
            model_name=settings.narration.voice_model,
            translate=translate,
            save_text=save_text,
            tts_provider=settings.narration.tts_provider,
            tts_api_base_url=settings.narration.tts_api_base_url,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
        )

        if isinstance(self.reader, EpubReader):
            self.cover_image_path: Optional[Path] = self.reader.get_cover_image(
                self.audiobook_path
            )
        else:
            self.cover_image_path = None
        self.chapter_titles: List[str] = []
        # Run state. Nothing is produced or published until create_m4b runs:
        # the number of Parts a long book was split into, the finished M4B
        # files (one, or every Part) and the Library item they were published as.
        self._chunk_count: Optional[int] = None
        self.m4b_outputs: List[Path] = []
        self.published_item: Optional[Path] = None
        # Why the Book key could not be computed, None while it can be. The
        # warning that nothing was published names it.
        self.book_key_error: Optional[str] = None
        self.book_metadata = self._build_book_metadata()

    def _book_source(self) -> BookSource:
        """What this run knows about the book, for metadata resolution.

        A reader that is a double has neither a parsed EPUB nor a path, so
        resolution falls back to the Narrator alone, as it did when the
        dispatch lived here.
        """
        parsed_epub = None
        ebook = None
        if isinstance(self.reader, EpubReader):
            book = getattr(self.reader, "book", None)
            if isinstance(book, epub.EpubBook):
                parsed_epub = book
                ebook = Path(self.reader.path)
        elif isinstance(self.reader, PdfReader):
            ebook = Path(self.reader.path)

        def book_text() -> str:
            if isinstance(self.reader, PdfReader):
                return self.reader.cleaned_text
            return epub_spine_text(self.reader.book)

        return BookSource(
            ebook=ebook,
            parsed_epub=parsed_epub,
            work_dir=Path(self.audiobook_path),
            narrators=[
                narrator_label(
                    getattr(self, "tts_provider", tts_provider_default()),
                    getattr(self, "speaker", None),
                    # The Kokoro-compatible API's model (--voice-model), which
                    # names the real engine, e.g. Phonon through Ollama.
                    model=getattr(self, "model_name", None),
                )
            ],
            fallback_title=str(self.title),
            language=self.language,
            cover=self.cover_image_path,
            cover_dir=Path(self.audiobook_path),
            text=book_text,
        )

    def _enrichment(self) -> Enrichment:
        """Which rungs of Metadata enrichment this run may use.

        Both rungs run when the run asks for enrichment, which by default is
        when it publishes a Library item; ``AUDIFY_METADATA_LOOKUP`` turns
        them off for every run on the machine. Rung 2 also needs this run's
        LLM client.
        """
        if not self.settings.enriches or not lookup_enabled():
            return Enrichment.off()
        llm_client = self.llm_client

        return Enrichment(
            catalogues=default_catalogues(),
            infer=metadata_generator(llm_client) if llm_client is not None else None,
            translate_to=getattr(self, "translate", None),
        )

    def _build_book_metadata(self) -> BookMetadata:
        """Book metadata for this run, adjusted for the rendition it produces.

        Resolution (ebook, override, enrichment, cover) is
        :func:`resolve_book_metadata`; what is left here is the rendition the
        run produces, which decides the folder title and whether the Library
        item holds the Source ebook.
        """
        resolved = resolve_book_metadata(self._book_source(), self._enrichment())
        metadata = resolved.metadata
        self.cover_image_path = resolved.cover
        self.title_translator = self._make_title_translator()
        if self.title_translator is not None:
            translate_metadata(metadata, self.title_translator)
        rendition = apply_rendition(
            metadata,
            task=self.task_name,
            requires_llm=self._requires_llm,
            translate_to=self.translation_target,
        )
        self.item_folder_title = rendition.folder_title
        self.include_ebook = rendition.include_ebook
        return rendition.metadata

    @property
    def translation_target(self) -> Optional[str]:
        """The language this run was translated into, or None.

        The same value the narration speaks (``self.translate``), decided
        once in the constructor: one run cannot be translated for its
        sentences and untranslated for its titles.
        """
        return getattr(self, "translate", None)

    def _make_title_translator(self) -> Optional[TitleTranslator]:
        """The title translator of a Translated rendition, or None."""
        target = self.translation_target
        if not target:
            return None
        source = self.language

        def translate(text: str) -> str:
            return translate_text(
                text,
                model=self.llm_model,
                src_lang=source,
                tgt_lang=target,
                base_url=self.llm_base_url,
            )

        return TitleTranslator(
            translation_cache_path(self.audiobook_path, target), translate
        )

    def published_chapter_titles(self) -> List[str]:
        """The chapter titles as the listener sees and hears them.

        ``chapter_titles`` keeps the book's own titles (what resume saves);
        a Translated rendition shows and announces them translated.
        """
        titles = getattr(self, "chapter_titles", [])  # empty before a run
        if self.title_translator is None:
            return list(titles)
        return self.title_translator.translate_all(titles)

    def _resolve_task_prompt(self) -> None:
        """Resolve the prompt and LLM params from task name or prompt file."""
        from audify.prompts.manager import PromptManager
        from audify.prompts.tasks import TaskRegistry

        manager = PromptManager()

        if self._prompt_file:
            self._task_prompt = manager.load_prompt_file(self._prompt_file)
            self._task_llm_params: dict = dict(_DEFAULT_LLM_PARAMS)
            self._requires_llm = True
            logger.info(f"Using custom prompt from: {self._prompt_file}")
        else:
            task_config = TaskRegistry.get(self.task_name)
            if task_config:
                self._task_prompt = task_config.prompt
                self._task_llm_params = task_config.get_llm_params()
                self._requires_llm = task_config.requires_llm
                logger.info(f"Using task '{self.task_name}' prompt")
            else:
                try:
                    self._task_prompt = manager.get_builtin_prompt(self.task_name)
                    self._task_llm_params = dict(_DEFAULT_LLM_PARAMS)
                    self._requires_llm = self.task_name != "direct"
                except FileNotFoundError:
                    self._task_prompt = AUDIOBOOK_PROMPT
                    self._task_llm_params = dict(_DEFAULT_LLM_PARAMS)
                    self._requires_llm = True
                    logger.warning(
                        f"Unknown task '{self.task_name}', "
                        "falling back to audiobook prompt"
                    )

    def _setup_paths(self, file_name_base: Path) -> None:
        """Sets up the necessary output paths for audiobook creation."""
        if not self.output_base_dir.exists():
            logger.info(f"Creating output base directory: {self.output_base_dir}")
            self.output_base_dir.mkdir(parents=True, exist_ok=True)

        # file_name_base is already a cleaned work name. Filtering it again
        # with \w would drop the combining marks it keeps (Devanagari and Thai
        # vowel signs), so titles that differ only in them would share a folder.
        folder_safe_name = file_name_base.stem
        folder_safe_name += selection_folder_suffix(
            getattr(self, "chapter_selection", None)
        )
        self.audiobook_path = self.output_base_dir / folder_safe_name
        self.audiobook_path.mkdir(parents=True, exist_ok=True)
        self.scripts_path = self.audiobook_path / "scripts"
        self.scripts_path.mkdir(parents=True, exist_ok=True)
        self.episodes_path = self.audiobook_path / "episodes"
        self.episodes_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Audiobook output directory set to: {self.audiobook_path}")

    def verify_tts_provider_available(self) -> None:
        """Verify TTS provider is available before starting synthesis.

        This check runs early to catch configuration issues before
        wasting time on LLM processing.

        Part of the public interface the QA graph (``audify/qa/``) drives; see
        :func:`audify.qa.graph.run_graph`.

        Raises:
            RuntimeError: If TTS provider is not available or misconfigured.
        """
        if _env_flag("AUDIFY_SKIP_TTS_PREFLIGHT", default=False):
            logger.warning(
                "Skipping TTS provider preflight because "
                "AUDIFY_SKIP_TTS_PREFLIGHT is enabled."
            )
            return

        # Some tests build instances via __new__ and don't initialize
        # BaseSynthesizer state. In that case, skip preflight.
        if not hasattr(self, "_tts_config"):
            logger.debug(
                "Skipping TTS preflight because synthesizer state is not initialized."
            )
            return

        verify_tts_ready(self._get_tts_config(), self.tts_provider, self.task_name)

    def get_tts_config(self) -> TTSAPIConfig:
        """Return the resolved TTS provider configuration.

        Public accessor over the synthesizer's own lookup, so the QA graph can
        read provider limits (``max_text_length``, for instance) without
        reaching into creator internals.
        """
        return self._get_tts_config()

    def _clean_text_for_audiobook(self, text: str) -> str:
        return clean_text_for_audiobook(text)

    def generate_audiobook_script(
        self, chapter_text: str, chapter_number: int, language: Optional[str] = None
    ) -> str:
        """Generate audiobook script for a single chapter."""

        logger.info(f"Generating audiobook script for Chapter {chapter_number}...")

        # Early exit for empty text (before reader access for safety).
        # Append a title to keep self.chapter_titles aligned with episode
        # indices used by M4B metadata creation.
        if not chapter_text.strip():
            logger.warning(f"No text found in Chapter {chapter_number}")
            title = ""
            reader = getattr(self, "reader", None)
            if reader is not None:
                if isinstance(reader, EpubReader):
                    title = str(reader.get_chapter_title(chapter_text) or "")
                if not title:
                    title = reader.path.stem
            if not title:
                title = f"Chapter {chapter_number}"
            self.chapter_titles.append(title)
            return "This chapter contains no readable text content."

        # Extract chapter title for metadata (needed whether we skip or not)
        chapter_title = (
            self.reader.get_chapter_title(chapter_text)
            if isinstance(self.reader, EpubReader)
            else self.reader.path.stem
        )
        logger.info(f"Chapter {chapter_number} title: {chapter_title}")

        # Check if episode MP3 already exists - if so, skip script generation
        episode_mp3_path = self.episodes_path / f"episode_{chapter_number:03d}.mp3"
        if episode_mp3_path.exists():
            logger.info(
                f"Episode {chapter_number} MP3 already exists, "
                "skipping script generation."
            )
            self.chapter_titles.append(chapter_title)
            return ""

        script_path = self.scripts_path / f"episode_{chapter_number:03d}_script.txt"
        if script_path.exists() and not self.confirm:
            logger.info(
                f"Script for Episode {chapter_number} already exists, loading..."
            )
            self.chapter_titles.append(chapter_title)
            logger.info(f"Chapter {chapter_number} title: {chapter_title}")
            with open(script_path, "r", encoding="utf-8") as f:
                return f.read()

        cleaned_text = self._clean_text_for_audiobook(chapter_text)
        logger.info(
            f"Cleaned text for Episode {chapter_number}:"
            " removed references and citations"
        )
        logger.info(
            f"Original length: {len(chapter_text.split())} words, "
            f"Cleaned length: {len(cleaned_text.split())} words"
        )

        if not self._requires_llm:
            logger.info(
                f"Skipping LLM for task '{self.task_name}', "
                "using cleaned text directly"
            )
            audiobook_script = cleaned_text
        elif len(cleaned_text.split()) < _MIN_CHAPTER_WORDS:
            logger.warning(
                f"Chapter {chapter_number} has very little text after cleaning. "
                "The generated audiobook may be very short."
            )
            audiobook_script = cleaned_text
        else:
            source_lang = language or self.language
            logger.debug(f"Using language: {source_lang}")
            logger.debug(f"Sample of chapter text:\n{cleaned_text[:500]}...")

            chunks = self._split_text_into_chunks(cleaned_text)
            if len(chunks) == 1:
                audiobook_script = self.llm_client.generate_script(
                    text=cleaned_text,
                    prompt=self._task_prompt,
                    language=source_lang,
                    **self._task_llm_params,
                )
            else:
                logger.info(
                    f"Chapter {chapter_number} ({len(cleaned_text.split())} words) "
                    f"split into {len(chunks)} chunks for LLM processing"
                )
                chunk_scripts: List[str] = []
                for idx, chunk in enumerate(chunks, 1):
                    logger.info(
                        f"  Processing chunk {idx}/{len(chunks)} "
                        f"({len(chunk.split())} words)…"
                    )
                    chunk_script = self.llm_client.generate_script(
                        text=chunk,
                        prompt=self._task_prompt,
                        language=source_lang,
                        **self._task_llm_params,
                    )
                    chunk_scripts.append(chunk_script)
                audiobook_script = " ".join(chunk_scripts)

        self.chapter_titles.append(chapter_title)

        # Save the script if requested
        if self.save_text:
            try:
                with open(script_path, "w", encoding="utf-8") as f:
                    f.write(audiobook_script)
                with open(
                    self.scripts_path / f"original_text_{chapter_number:03d}.txt",
                    "w",
                    encoding="utf-8",
                ) as f:
                    f.write(cleaned_text)
                logger.info(f"Saved audiobook script to: {script_path}")
            except IOError as e:
                logger.error(f"Failed to save script for Episode {chapter_number}: {e}")

        return audiobook_script

    def synthesize_episode(
        self,
        audiobook_script: str,
        episode_number: int,
        max_text_length: Optional[int] = None,
        title: Optional[str] = None,
    ) -> Path:
        """Synthesizes a single audiobook episode from script.

        *max_text_length* overrides the TTS batch size for this episode (used by
        the cycle-3 retry edge to re-chunk smaller); ``None`` uses the provider
        default.

        *title*, when provided, is spoken at the start of the episode followed
        by a short pause so the listener knows a new chapter has started.
        """
        logger.info(f"Synthesizing Audiobook Episode {episode_number}...")
        # Use standardized episode file naming (tests expect episode_###.wav)
        episode_wav_path = self.episodes_path / f"episode_{episode_number:03d}.wav"
        episode_mp3_path = episode_wav_path.with_suffix(".mp3")

        if episode_mp3_path.exists():
            logger.info(
                f"Episode {episode_number} MP3 already exists, skipping synthesis."
            )
            return episode_mp3_path

        if not audiobook_script.strip():
            logger.warning(f"Episode {episode_number} contains no text to synthesize.")
            return episode_mp3_path

        # Break script into sentences for better TTS processing
        sentences = self._break_script_into_segments(audiobook_script)

        # If translation is enabled, translate each sentence before synthesis
        if getattr(self, "translate", None):
            translated_sentences = []
            src_lang = self.language or self.resolved_language
            for s in sentences:
                try:
                    translated_sentences.append(
                        translate_sentence(
                            s,
                            model=self.llm_model,
                            src_lang=src_lang,
                            tgt_lang=self.translate,
                            base_url=self.llm_base_url,
                        )
                    )
                except Exception:
                    # On translation failure, fall back to original sentence
                    translated_sentences.append(s)
            sentences = translated_sentences

        if not sentences:
            logger.warning(
                f"No sentences extracted from Episode {episode_number} script."
            )
            return episode_mp3_path

        try:
            self._synthesize_sentences(
                sentences, episode_wav_path, max_text_length=max_text_length
            )
            # Announce the chapter title (with a short pause) so the listener
            # knows a new chapter has started. A Translated rendition
            # announces the title its chapter marker shows; when no title
            # translator was built (the ebook's declared language already
            # matches --translate) the helper still translates it, so the
            # announcement never falls behind the narration.
            if title and self.title_translator is not None:
                title = self.title_translator.translate(title)
            self._prepend_title_announcement(
                title,
                episode_wav_path,
                translate_title=self.title_translator is None,
            )
            return self._convert_to_mp3(episode_wav_path)
        except Exception as e:
            logger.error(
                f"TTS synthesis failed for Episode {episode_number}: {e}",
                exc_info=True,
            )
            # Log details about TTS provider configuration for debugging
            tts_config = self._get_tts_config()
            logger.error(
                f"TTS Provider: {tts_config.provider_name}, "
                f"Voice: {tts_config.voice}, Language: {tts_config.language}"
            )
            base_url = getattr(tts_config, "base_url", None)
            if base_url:
                logger.error(f"TTS API URL: {base_url}")
            raise

    def _split_text_into_chunks(
        self, text: str, max_words: int = _MAX_WORDS_PER_LLM_CHUNK
    ) -> List[str]:
        """Split *text* into chunks of at most *max_words* words.

        Splits preferentially at blank-line (paragraph) boundaries so each
        chunk is a coherent block of prose.  If a single paragraph exceeds
        *max_words*, it is split by word count alone.

        Returns a list with a single element when the text already fits
        within the limit.
        """
        words = text.split()
        if len(words) <= max_words:
            return [text]

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        chunks: List[str] = []
        current_words: List[str] = []
        current_count = 0

        for paragraph in paragraphs:
            para_words = paragraph.split()
            para_count = len(para_words)

            # Flush the current buffer before starting a new paragraph when
            # adding it would exceed the limit.
            if current_count + para_count > max_words and current_words:
                chunks.append(" ".join(current_words))
                current_words = []
                current_count = 0

            if para_count > max_words:
                # A single oversized paragraph: split by word count.
                for start in range(0, para_count, max_words):
                    chunks.append(" ".join(para_words[start : start + max_words]))
            else:
                current_words.extend(para_words)
                current_count += para_count

        if current_words:
            chunks.append(" ".join(current_words))

        result = chunks if chunks else [text]

        # Lightweight token-size safety net: warn if any chunk is likely to
        # exceed the LLM context window.  Uses the ~4 chars/token heuristic.
        num_ctx = _DEFAULT_LLM_PARAMS["num_ctx"]
        num_predict = _DEFAULT_LLM_PARAMS["num_predict"]
        max_input_tokens = num_ctx - num_predict
        for idx, chunk in enumerate(result):
            estimated_tokens = len(chunk) / 4
            if estimated_tokens > max_input_tokens * 0.9:
                logger.warning(
                    f"LLM chunk {idx + 1}/{len(result)} may exceed context "
                    f"window: ~{estimated_tokens:.0f} estimated tokens vs "
                    f"{max_input_tokens} available input tokens. Consider "
                    "reducing --max-chapters or the source text size."
                )

        return result

    def _break_script_into_segments(self, script: str) -> List[str]:
        """Break script into ≤200-char segments for better TTS chunking."""
        sentences = break_text_into_sentences(script)
        segments: list[str] = []
        current = ""
        for sentence in sentences:
            if current and len(current + " " + sentence) > 200:
                segments.append(current.strip())
                current = sentence
            else:
                current = (current + " " + sentence) if current else sentence
        if current.strip():
            segments.append(current.strip())
        return [s for s in segments if s.strip()]

    def save_chapter_titles(self) -> None:
        """Persist chapter titles for synthesize-only mode.

        Part of the public interface the QA graph (``audify/qa/``) drives.
        """
        path = self.scripts_path / "chapter_titles.json"
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.chapter_titles, f, indent=2, ensure_ascii=False)
            logger.debug(f"Saved chapter titles to {path}")
        except IOError as e:
            logger.warning(f"Failed to save chapter titles: {e}")

    def load_chapter_titles(self) -> list[str]:
        """Load chapter titles from JSON saved during a previous process-only run.

        Part of the public interface the QA graph (``audify/qa/``) drives.
        """
        path = self.scripts_path / "chapter_titles.json"
        if not path.exists():
            logger.warning("No chapter_titles.json found for synthesize-only mode")
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list) or not all(
                isinstance(t, str) for t in data
            ):
                logger.warning(
                    "chapter_titles.json has unexpected format "
                    "(expected list of strings), ignoring"
                )
                return []
            return data
        except (IOError, json.JSONDecodeError) as e:
            logger.warning(f"Failed to load chapter titles: {e}")
            return []

    def validate_chapters(self, script_word_counts: list[tuple[str, int]]) -> None:
        """Log a word-count table and warn about suspiciously short chapters.

        Part of the public interface the QA graph (``audify/qa/``) drives.

        This reports; it does not decide. Short chapters are warned about and
        the run continues, so there is nothing for a caller to act on and
        nothing is returned.
        """
        if not script_word_counts:
            return

        # Print an aligned table header
        sep = "-" * 72
        logger.info("Chapter word-count validation:\n" + sep)
        logger.info(f"{'#':>4}  {'Title':<50} {'Words':>6}  Status")
        logger.info(sep)

        flagged: list[tuple[str, int, str]] = []
        for idx, (title, wc) in enumerate(script_word_counts, 1):
            if wc < _MIN_CHAPTER_WORDS:
                status = "⚠ SHORT"
                flagged.append((title, wc, f"Chapter {idx}: {wc} words"))
            else:
                status = "OK"
            # Truncate long titles for the table
            display_title = (title[:47] + "...") if len(title) > 50 else title
            logger.info(f"{idx:>4}  {display_title:<50} {wc:>6}  {status}")

        logger.info(sep)

        if flagged:
            summary = "; ".join(entry[2] for entry in flagged)
            logger.warning(
                f"Found {len(flagged)} short chapter(s): {summary}\n"
                "Consider reviewing the chapter titles in the table above. "
                "If they appear to be fragments of a larger chapter, the TOC "
                "grouping may need adjustment."
            )
        else:
            logger.info("All chapters have sufficient content. ✓")

    def _synthesize_from_existing_scripts(self) -> list[Path]:
        """Load saved scripts from the filesystem and synthesize TTS audio.

        Called when *mode* is ``"synthesize"``.  Scans
        ``scripts_path/episode_XXX_script.txt`` files, synthesises each,
        and produces the final M4B.
        """
        self.verify_tts_provider_available()

        script_files = sorted(self.scripts_path.glob("episode_*_script.txt"))
        if not script_files:
            hint = (
                " A --chapters run keeps its scripts in its own folder, so use "
                "the same --chapters value as the --process-only run."
                if self.chapter_selection
                else ""
            )
            logger.error(
                "No existing scripts found for synthesize-only mode in "
                f"{self.scripts_path}. "
                "Run with --process-only (or no flag) first to generate scripts."
                + hint
            )
            return []

        episode_paths: list[Path] = []
        self.chapter_titles = self.load_chapter_titles()

        for script_file in script_files:
            # Extract episode number from filename
            try:
                episode_num = int(script_file.stem.split("_")[1])
            except (IndexError, ValueError):
                logger.warning(
                    f"Could not parse episode number from {script_file.name}"
                )
                continue

            try:
                with open(script_file, "r", encoding="utf-8") as f:
                    audiobook_script = f.read()
            except IOError as e:
                logger.warning(f"Could not read {script_file}: {e}")
                continue

            # Progress and title display
            chapter_title = (
                self.chapter_titles[episode_num - 1]
                if episode_num <= len(self.chapter_titles)
                else f"Episode {episode_num}"
            )
            text_snippet = " ".join(audiobook_script.split()[:100])
            self.progress.print_chapter_start(episode_num, chapter_title, text_snippet)

            self.progress.set_phase("Synthesizing")
            episode_path = self.synthesize_episode(
                audiobook_script, episode_num, title=chapter_title
            )

            if episode_path.exists():
                episode_paths.append(episode_path)
                logger.info(
                    f"Successfully created Episode {episode_num}: {episode_path}"
                )
            else:
                logger.warning(f"Failed to create Episode {episode_num}")

        if episode_paths:
            logger.info(
                f"Synthesize-only complete. Created {len(episode_paths)} episodes."
            )
            self.create_m4b()

        return episode_paths

    def apply_chapter_filters(self, chapters: List[str]) -> List[str]:
        """Apply ``chapter_selection`` (--chapters), then ``max_chapters``."""
        return filter_chapters(chapters, self.chapter_selection, self.max_chapters)

    def create_audiobook_series(self) -> List[Path]:
        """Create audiobook series from all chapters.

        Behaviour depends on ``self.mode``:

        * ``"full"`` (default): extract → generate scripts → validate → synthesise → M4B
        * ``"process"``: extract → generate scripts → validate → save → stop
        * ``"synthesize"``: load saved scripts → synthesise → M4B
        """
        # Synthesize-only short-circuit: load existing scripts and run TTS.
        if self.mode == "synthesize":
            return self._synthesize_from_existing_scripts()

        logger.info("Starting audiobook series creation...")

        # Verify TTS provider before processing, but do not hard-fail unless
        # strict preflight is explicitly enabled.  Skip in process-only mode
        # since no synthesis will happen.
        if self.mode != "process":
            self.verify_tts_provider_available()

        if isinstance(self.reader, EpubReader):
            chapters = self.reader.get_chapters()
        else:
            chapters = [self.reader.cleaned_text]

        total_chapters = len(chapters)
        chapters = self.apply_chapter_filters(chapters)
        num_chapters = len(chapters)

        logger.info(f"Creating audiobook series with {num_chapters} episodes...")

        # Prepare chapter titles for display
        chapter_titles = []
        for i, chapter_content in enumerate(chapters, 1):
            if isinstance(self.reader, EpubReader):
                title = str(self.reader.get_chapter_title(chapter_content))
            else:
                title = f"Chapter {i}"
            chapter_titles.append(title)

        # Display table of contents. With a selection, label each episode
        # with its chapter number in the book, the number --chapters takes.
        if self.chapter_selection:
            self.source_chapter_numbers = kept_chapter_numbers(
                total_chapters, self.chapter_selection, self.max_chapters
            )
        self.progress.stop()
        self.progress.print_table_of_contents(
            label_titles_with_book_numbers(
                chapter_titles, self.source_chapter_numbers
            )
        )
        self.progress.start()

        if self.confirm:
            self.progress.stop()
            response = input(f"Create {num_chapters} audiobook episodes? (y/N): ")
            if response.lower() not in ["y", "yes"]:
                logger.info("Audiobook creation cancelled by user.")
                return []
            self.progress.start()

        # ------------------------------------------------------------------
        # Phase 1 - generate scripts for every chapter
        # ------------------------------------------------------------------
        script_word_counts: list[tuple[str, int]] = []
        chapter_scripts: list[tuple[int, str]] = []

        for i, chapter_content in enumerate(
            track(chapters, description="Creating Audiobook Scripts")
        ):
            episode_number = i + 1
            chapter_title = chapter_titles[i]

            cleaned_content = clean_text_for_audiobook(chapter_content)
            text_snippet = " ".join(cleaned_content.split()[:100])

            try:
                self.progress.print_chapter_start(
                    episode_number, chapter_title, text_snippet
                )

                self.progress.set_phase("Generating")
                audiobook_script = self.generate_audiobook_script(
                    chapter_content,
                    episode_number,
                )
                chapter_scripts.append((episode_number, audiobook_script))

                # Resumed episodes return "" — exclude them from validation
                # so they don't trigger spurious SHORT warnings.
                if audiobook_script:
                    word_count = len(audiobook_script.split())
                    script_word_counts.append((chapter_title, word_count))

            except LLMAuthenticationError:
                raise
            except Exception as e:
                logger.error(
                    f"Error generating script for Episode {episode_number}: {e}",
                    exc_info=True,
                )
                # Preserve positional alignment for episode-indexed metadata.
                if len(self.chapter_titles) < episode_number:
                    self.chapter_titles.append(chapter_title)
                continue

        # ------------------------------------------------------------------
        # Phase 2 - validate chapter lengths
        # ------------------------------------------------------------------
        self.progress.set_phase("Validating")
        self.validate_chapters(script_word_counts)
        self.save_chapter_titles()

        # In process-only mode we stop before TTS synthesis.
        if self.mode == "process":
            logger.info(
                "Process-only mode: scripts generated and saved. "
                "To synthesise audio, re-run with --synthesize-only."
            )
            return []

        # ------------------------------------------------------------------
        # Phase 3 - synthesise TTS audio
        # ------------------------------------------------------------------
        episode_paths: list[Path] = []

        # Track which episodes passed duration check (for validation)
        short_episodes: list[int] = []

        for episode_number, audiobook_script in chapter_scripts:
            chapter_title = chapter_titles[episode_number - 1]
            text_snippet = " ".join(audiobook_script.split()[:100])
            script_word_count = len(audiobook_script.split())

            try:
                self.progress.print_chapter_start(
                    episode_number, chapter_title, text_snippet
                )

                self.progress.set_phase("Synthesizing")
                episode_path = self.synthesize_episode(
                    audiobook_script, episode_number, title=chapter_title
                )

                if episode_path.exists():
                    episode_paths.append(episode_path)
                    logger.info(
                        f"Successfully created Episode {episode_number}: {episode_path}"
                    )

                    # Check chapter duration against expected length
                    duration_ok = check_chapter_during_synthesis(
                        chapter_number=episode_number,
                        chapter_title=chapter_title,
                        audio_path=episode_path,
                        script_word_count=script_word_count,
                        confirm=self.confirm,
                        threshold=0.7,  # 70% of expected duration minimum
                        warn_stop=self.warn_stop,
                    )

                    if not duration_ok:
                        short_episodes.append(episode_number)
                        logger.warning(
                            f"Episode {episode_number} failed duration check. "
                            f"User chose to abort audiobook generation."
                        )
                        # Clear episode_paths to signal failure
                        episode_paths = []
                        return episode_paths
                else:
                    logger.warning(f"Failed to create Episode {episode_number}")

            except TTSSynthesisError:
                raise  # TTS failures must not be silently skipped
            except Exception as e:
                logger.error(
                    f"Error creating Episode {episode_number}: {e}",
                    exc_info=True,
                )
                continue

        logger.info(
            "Audiobook series creation complete. "
            f"Created {len(episode_paths)} episodes."
        )

        if episode_paths:
            self.create_m4b()

            # Verify complete audiobook if source file is available
            audiobook_m4b = self.audiobook_path / (
                self.file_name.stem + ".m4b"
            )
            if audiobook_m4b.exists():
                try:
                    verification_ok = verify_complete_audiobook(
                        source_path=self.path,
                        audiobook_path=audiobook_m4b,
                        confirm=self.confirm,
                        duration_ratio_threshold=0.6,  # 60% of expected minimum
                        warn_stop=self.warn_stop,
                    )
                    if not verification_ok:
                        logger.warning(
                            "Audiobook verification failed. User chose to abort."
                        )
                except Exception as e:
                    logger.warning(
                        f"Could not verify audiobook: {e}. "
                        f"Audiobook still generated successfully."
                    )

        return episode_paths

    def _episode_tracks(self) -> List[Track]:
        """The Episodes of this run, each with the chapter it narrates."""
        return episode_tracks(self.episodes_path, self.published_chapter_titles())

    def create_m4b(self) -> None:
        """Assembles the Episodes into the finished audio, then publishes it."""
        self.progress.set_phase("Combining")
        logger.info("Starting M4B creation process for audiobook...")

        tracks = self._episode_tracks()
        if not tracks:
            logger.error("No episode MP3 files found to create M4B.")
            return

        assembled = assemble_audio(
            AssemblyRequest(
                tracks=tracks,
                work_dir=self.audiobook_path,
                name=str(self.file_name),
                tags=self._book_tags,
                cover=self.cover_image_path,
                max_part_hours=self.settings.max_part_hours,
            )
        )
        self.m4b_outputs = list(assembled.parts)
        self._publish_library_item()

    def _whole_book_chapters(self) -> List[ChapterMark]:
        """The book's one continuous chapter list, across every Part."""
        return list(chapter_marks(self._episode_tracks()))

    def _rendition(self) -> Rendition:
        """The Rendition this run publishes.

        Its parts were decided by one ``apply_rendition`` call while the Book
        metadata was built; reading the Book metadata here (rather than the
        copy made then) keeps a later metadata change visible to Publish.
        """
        return Rendition(
            metadata=self.book_metadata,
            folder_title=self.item_folder_title,
            include_ebook=self.include_ebook,
            task=self.task_name,
            translation_target=self.translation_target or None,
        )

    def _book_key(self) -> Optional[str]:
        """The book's key across runs, or None when it cannot be computed.

        The reason is kept, not logged here: a run that publishes nothing
        says so in one warning, with the reason in it.
        """
        try:
            if isinstance(self.reader, PdfReader):
                return book_key_from_text(self.reader.cleaned_text)
            return book_key_from_epub(self.path)
        except Exception as e:
            self.book_key_error = str(e)
            return None

    def _publish_request(
        self, library_root: Path, outputs: List[Path]
    ) -> PublishRequest:
        """What this finished run asks Publish to put into the Library."""
        return PublishRequest(
            library_root=library_root,
            rendition=self._rendition(),
            audio=outputs,
            book_key=self._book_key(),
            chapters=self._whole_book_chapters(),
            source_ebook=self.path,
            cover=self.cover_image_path,
            selection=selection_label(self.chapter_selection, self.max_chapters),
            replace_item=self.replace_item,
            missing_episodes=missing_episode_numbers(self.episodes_path),
            manifest_extra={"provenance": dict(self.book_metadata.provenance)},
        )

    def _no_book_key_message(self, plan: PublishPlan) -> str:
        """Why a run without a Book key published nothing, or a new item.

        The Book key is what finds the book's own Library item, so a run
        that could not compute one cannot Re-publish; saying only that the
        folder exists would leave the reason unexplained.
        """
        reason = self.book_key_error or "the book's text could not be read"
        book = self.book_metadata.title or self.path.name
        if plan.action is PublishAction.REFUSE:
            return (
                f'Nothing was published for "{book}": its Book key could not be '
                f"computed ({reason}), so this run could not recognise the "
                f"book's own Library item. {plan.refusal}. The audio stays in "
                f"{self.audiobook_path}."
            )
        return (
            f'Published "{book}" as a new Library item without a Book key '
            f"({reason}), so a later run cannot recognise it and will not "
            "Re-publish it."
        )

    def _refusal_message(self, plan: PublishPlan, outputs: List[Path]) -> str:
        """Why a refused plan published nothing, for a run that has a key."""
        if plan.existing is not None:
            return (
                f"{plan.refusal}. Not replacing it; pass --replace-item to "
                f"replace it. The M4B stays in "
                f"{', '.join(str(p.parent) for p in outputs)}."
            )
        return f"{plan.refusal}. Not overwriting it."

    def _publish_library_item(self) -> Optional[Path]:
        """Publish the finished book into the Library root, when one is set.

        The M4B stays in the Work directory either way, so a publishing
        failure is logged rather than raised: the run's output is not lost.
        """
        library_root = self.library_root
        outputs = self.m4b_outputs
        if library_root is None:
            return None
        if not outputs:
            logger.error("No complete M4B output; nothing published to the library.")
            return None
        try:
            plan = plan_publish(self._publish_request(library_root, outputs))
            if plan.identity is None:
                logger.warning(self._no_book_key_message(plan))
            elif plan.action is PublishAction.REFUSE:
                logger.error(self._refusal_message(plan, outputs))
            if plan.action is PublishAction.REFUSE:
                return None
            item = apply_publish(plan)
        except Exception as e:
            logger.error(f"Publishing the Library item failed: {e}", exc_info=True)
            return None
        missing = plan.request.missing_episodes
        if missing:
            logger.warning(
                f"{describe_missing_episodes(missing)}; the Library item is "
                f"published and marked incomplete in its manifest."
            )
        self.published_item = item
        return item

    def synthesize(self) -> Path:
        """Main synthesis method - creates the audiobook series."""
        try:
            self.progress.start()
            self.progress.set_phase("Reading")
            logger.info(f"Starting audiobook creation for: {self.path.name}")
            episode_paths = self.create_audiobook_series()

            if episode_paths:
                logger.info(
                    f"Audiobook series complete with {len(episode_paths)} episodes"
                )
                return self.audiobook_path

            if self.mode == "process":
                logger.info(
                    "Process-only mode completed. Scripts are saved — "
                    "no audio was synthesized."
                )
            elif self.mode == "synthesize":
                logger.info(
                    "Synthesize-only mode completed — no episodes were produced."
                )
            else:
                logger.error("No audiobook episodes were created successfully")
            return self.audiobook_path
        finally:
            self.progress.stop()


class AudiobookEpubCreator(AudiobookCreator):
    """Specialized audiobook creator for EPUB files."""

    def __init__(self, **keywords: Any):
        super().__init__(**keywords)
        if not hasattr(self.reader, "get_chapters"):
            raise ValueError("AudiobookEpubCreator requires an EPUB reader")


class AudiobookPdfCreator(AudiobookCreator):
    """Specialized audiobook creator for PDF files."""

    def create_audiobook_series(self) -> List[Path]:
        """Create a single audiobook episode from the PDF content.

        Behaviour depends on ``self.mode``:

        * ``"full"`` (default): extract → generate script → synthesise → M4B
        * ``"process"``: extract → generate script → save → validate → stop
        * ``"synthesize"``: load saved script → synthesise → M4B
        """
        logger.info("Creating audiobook episode from PDF...")

        # Synthesize-only short-circuit: load existing script and run TTS.
        if self.mode == "synthesize":
            return self._synthesize_from_existing_scripts()

        # Verify TTS provider before processing, but do not hard-fail unless
        # strict preflight is explicitly enabled.  Skip in process-only mode
        # since no synthesis will happen.
        if self.mode != "process":
            self.verify_tts_provider_available()

        # Get the full PDF content
        if isinstance(self.reader, PdfReader):
            pdf_text = self.reader.cleaned_text
        else:
            raise ValueError("AudiobookPdfCreator requires a PDF reader")
        logger.info(f"Extracted PDF text length: {len(pdf_text.split())} words")
        if not pdf_text.strip():
            logger.error("No text found in PDF")
            return []

        if self.confirm:
            self.progress.stop()  # Stop spinner before showing confirmation
            response = input("Create audiobook episode from PDF? (y/N): ")
            if response.lower() not in ["y", "yes"]:
                logger.info("Audiobook creation cancelled by user.")
                return []
            self.progress.start()  # Restart spinner after user confirms

        try:
            logger.info(f"Using language: {self.language}")
            if len(pdf_text.split()) < 200:
                logger.warning(
                    "PDF has very little text. "
                    "The generated audiobook may be very short."
                )

            audiobook_script = self.generate_audiobook_script(pdf_text, 1)

            if self.mode == "process":
                logger.info(
                    "Process-only mode completed. Script is saved — "
                    "no audio was synthesized."
                )
                return []

            episode_path = self.synthesize_episode(
                audiobook_script, 1, title=self.title
            )

            if episode_path.exists():
                logger.info(f"Successfully created audiobook episode: {episode_path}")
                # The same position the chapter loop assembles from: the
                # finished audio, and the Library item, are made in the tail
                # of create_m4b.
                self.create_m4b()
                return [episode_path]
            else:
                logger.warning("Failed to create audiobook episode")
                return []

        except LLMAuthenticationError:
            # A rejected key fails every episode the same way: stop the run.
            raise
        except Exception as e:
            logger.error(f"Error creating audiobook episode: {e}", exc_info=True)
            return []


class DirectoryAudiobookCreator:
    """Creates a single audiobook from multiple files in a directory."""

    def __init_progress(self) -> None:
        """Initialize progress indicator if not already done."""
        if not hasattr(self, "_progress"):
            self._progress = ProgressIndicator()

    @property
    def progress(self) -> ProgressIndicator:
        """Lazy-initialized progress indicator."""
        self.__init_progress()
        return self._progress

    @progress.setter
    def progress(self, value: ProgressIndicator) -> None:
        """Set progress indicator."""
        self._progress = value

    def __init__(self, *, settings: RunSettings):
        """Build a directory run from one settings value.

        Args:
            settings: everything this run was asked to do
                (:class:`~audify.run_settings.RunSettings`). Its source is the
                directory, and each file's run is derived from it, so the
                whole directory is narrated by one voice with one task.

        Raises:
            ValueError: the source is not a directory.
        """
        self.directory_path = Path(settings.source)
        if not self.directory_path.is_dir():
            raise ValueError(f"Path is not a directory: {self.directory_path}")

        self.settings = settings
        self.mode = settings.mode

        # A directory of articles carries no metadata to detect a language
        # from, so a run that states none narrates in English.
        self.language = settings.narration.language or "en"
        self.voice = settings.narration.voice
        self.model_name = settings.narration.voice_model
        # The same one answer as a single book's run: translating into the
        # language the run already reads is no translation.
        self.translate = translation_target(
            settings.narration.translate, self.language
        )
        self.save_text = settings.scripting.save_text
        self.llm_base_url = settings.scripting.llm_base_url
        self.llm_model = settings.scripting.llm_model
        self.confirm = settings.checks.confirm
        self.warn_stop = settings.checks.warn_stop
        self.tts_provider = settings.narration.tts_provider
        self.task = settings.scripting.task
        self.prompt_file = settings.scripting.prompt_file
        self.progress = ProgressIndicator()

        # Setup output paths
        self.output_base_dir = settings.work_dir
        if not self.output_base_dir.exists():
            self.output_base_dir.mkdir(parents=True, exist_ok=True)

        # Create directory-specific title
        self.title = self.directory_path.name
        self.file_name = Path(work_folder_name(self.title, self.directory_path))
        self._setup_paths(self.file_name)

        # Initialize TTS synthesizer for titles
        self.tts_synthesizer = BaseSynthesizer(
            path=str(self.directory_path),
            language=self.language,
            voice=self.voice,
            model_name=self.model_name,
            translate=self.translate,
            save_text=False,
            tts_provider=self.tts_provider,
            tts_api_base_url=settings.narration.tts_api_base_url,
            llm_model=self.llm_model,
            llm_base_url=self.llm_base_url,
        )

        self.chapter_titles: List[str] = []
        self.episode_paths: List[Path] = []

    def _setup_paths(self, file_name_base: Path) -> None:
        """Sets up the necessary output paths for audiobook creation."""
        if not self.output_base_dir.exists():
            logger.info(f"Creating output base directory: {self.output_base_dir}")
            self.output_base_dir.mkdir(parents=True, exist_ok=True)

        # Already a cleaned work name; see AudiobookCreator._setup_paths.
        folder_safe_name = file_name_base.stem
        self.audiobook_path = self.output_base_dir / folder_safe_name
        self.audiobook_path.mkdir(parents=True, exist_ok=True)
        self.scripts_path = self.audiobook_path / "scripts"
        self.scripts_path.mkdir(parents=True, exist_ok=True)
        self.episodes_path = self.audiobook_path / "episodes"
        self.episodes_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Audiobook output directory set to: {self.audiobook_path}")

    def _get_supported_files(self) -> List[Path]:
        """Get all supported files from the directory."""
        supported_extensions = {".epub", ".pdf", ".txt", ".md"}
        files = []
        for file_path in sorted(self.directory_path.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                files.append(file_path)
        logger.info(f"Found {len(files)} supported files in directory")
        return files

    def _synthesize_title_audio(
        self, title: str, episode_number: int
    ) -> Optional[Path]:
        """Synthesize the title as audio."""
        logger.info(f"Synthesizing title for episode {episode_number}: {title}")
        title_wav_path = self.episodes_path / f"title_{episode_number:03d}.wav"
        title_mp3_path = title_wav_path.with_suffix(".mp3")

        if title_mp3_path.exists():
            logger.info(f"Title audio for episode {episode_number} already exists")
            return title_mp3_path

        # Create title text with pause
        title_text = f"{title}."
        sentences = [title_text]

        try:
            self.tts_synthesizer._synthesize_sentences(sentences, title_wav_path)
            return AudioProcessor.convert_wav_to_mp3(title_wav_path)
        except Exception as e:
            logger.error(f"Error synthesizing title for episode {episode_number}: {e}")
            return None

    def _process_single_file(
        self, file_path: Path, episode_number: int
    ) -> Optional[Path]:
        """Process a single file and create an episode with title."""
        logger.info(f"Processing file {episode_number}: {file_path.name}")

        # Get the article title from filename
        article_title = file_path.stem.replace("_", " ").replace("-", " ")
        self.chapter_titles.append(article_title)

        # Create an audiobook creator for this single file
        try:
            file_extension = file_path.suffix.lower()
            creator: Union[AudiobookEpubCreator, AudiobookPdfCreator]

            if file_extension in [".txt", ".md"]:
                # For text files, create a simple episode
                return self.process_text_file(file_path, episode_number, article_title)
            if file_extension not in (".epub", ".pdf"):
                logger.warning(f"Unsupported file format: {file_extension}")
                return None

            # One file of this run: the directory's narration and task, this
            # file's own source and working folder.
            inner_run = self.settings.inner_run(
                source=file_path,
                work_dir=self.audiobook_path / f"temp_{episode_number:03d}",
            )
            if file_extension == ".epub":
                creator = AudiobookEpubCreator(settings=inner_run)
            else:
                creator = AudiobookPdfCreator(settings=inner_run)

            # Generate audiobook for this file
            creator.create_audiobook_series()

            # Find the generated MP3 files
            if file_extension == ".epub":
                temp_episodes = sorted(creator.episodes_path.glob("episode_*.mp3"))
            else:
                temp_episodes = sorted(creator.episodes_path.glob("episode_*.mp3"))

            if not temp_episodes:
                logger.warning(f"No episodes generated for {file_path.name}")
                return None

            # Combine all episodes from this file
            combined_audio = AudioSegment.empty()

            # Add title audio first
            title_audio_path = self._synthesize_title_audio(
                article_title, episode_number
            )
            if title_audio_path and title_audio_path.exists():
                try:
                    title_audio = AudioSegment.from_mp3(title_audio_path)
                    combined_audio += title_audio
                    # Add a short pause after title
                    combined_audio += AudioSegment.silent(
                        duration=CHAPTER_TITLE_PAUSE_MS
                    )
                except Exception as e:
                    logger.error(f"Error adding title audio: {e}")

            # Add all episode audio
            for episode_path in temp_episodes:
                try:
                    episode_audio = AudioSegment.from_mp3(episode_path)
                    combined_audio += episode_audio
                except Exception as e:
                    logger.error(f"Error adding episode audio from {episode_path}: {e}")

            # Export combined episode
            episode_filename = f"episode_{episode_number:03d}.mp3"
            final_episode_path = self.episodes_path / episode_filename
            combined_audio.export(final_episode_path, format="mp3", bitrate="128k")

            logger.info(f"Created combined episode: {final_episode_path}")
            return final_episode_path

        except LLMAuthenticationError:
            # A rejected key fails every file the same way: stop the run.
            raise
        except Exception as e:
            logger.error(f"Error processing file {file_path.name}: {e}", exc_info=True)
            return None

    def process_text_file(
        self, file_path: Path, episode_number: int, article_title: str
    ) -> Optional[Path]:
        """Turn one TXT or MD file into an episode of the directory audiobook.

        TXT and MD input does not go through a reader: this is where it is
        read, so it is public and the documentation can point newcomers at
        it. Returns the episode audio, or None when the mode wrote no audio
        or the file could not be narrated.

        Respects ``self.mode``:
        * ``"process"``: generate and save the script, then return without TTS.
        * ``"synthesize"``: load a previously saved script and synthesise audio.
        * ``"full"`` (default): generate script *and* synthesise audio.
        """
        try:
            script_path = (
                self.scripts_path / f"episode_{episode_number:03d}_script.txt"
            )

            if self.mode == "synthesize":
                # Load a previously saved script instead of running LLM.
                if script_path.exists():
                    with open(script_path, "r", encoding="utf-8") as f:
                        audiobook_script = f.read()
                    logger.info(
                        f"Loaded existing script for episode {episode_number}"
                    )
                else:
                    logger.error(
                        f"No saved script for episode {episode_number}. "
                        "Synthesize-only mode requires an existing script. "
                        "Run generation first (full/process mode) or provide "
                        "saved scripts."
                    )
                    return None
            else:
                audiobook_script = self._generate_text_script(
                    file_path, episode_number, script_path
                )

            if self.mode == "process":
                logger.info(
                    f"Process-only mode: script for episode {episode_number} saved."
                )
                return None

            title_audio_path = self._synthesize_title_audio(
                article_title, episode_number
            )

            content_wav_path = self.episodes_path / f"content_{episode_number:03d}.wav"
            sentences = break_text_into_sentences(audiobook_script)

            if self.translate:
                translated_sentences = []
                for s in sentences:
                    try:
                        translated_sentences.append(
                            translate_sentence(
                                s,
                                model=self.llm_model,
                                src_lang=self.language,
                                tgt_lang=self.translate,
                                base_url=self.llm_base_url,
                            )
                        )
                    except Exception:
                        translated_sentences.append(s)
                sentences = translated_sentences

            self.tts_synthesizer._synthesize_sentences(sentences, content_wav_path)
            content_mp3_path = AudioProcessor.convert_wav_to_mp3(content_wav_path)

            combined_audio = AudioSegment.empty()
            if title_audio_path and title_audio_path.exists():
                combined_audio += AudioSegment.from_mp3(title_audio_path)
                combined_audio += AudioSegment.silent(
                    duration=CHAPTER_TITLE_PAUSE_MS
                )

            combined_audio += AudioSegment.from_mp3(content_mp3_path)

            final_episode_path = (
                self.episodes_path / f"episode_{episode_number:03d}.mp3"
            )
            combined_audio.export(final_episode_path, format="mp3", bitrate="128k")

            logger.info(f"Created episode from text file: {final_episode_path}")
            return final_episode_path

        except LLMAuthenticationError:
            raise
        except Exception as e:
            logger.error(
                f"Error processing text file {file_path.name}: {e}", exc_info=True
            )
            return None

    def _generate_text_script(
        self, file_path: Path, episode_number: int, script_path: Path
    ) -> str:
        """Run LLM script generation for a text file and optionally save it."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        cleaned_content = self._clean_text_for_audiobook(content)

        llm_client = LLMClient(self.llm_base_url, self.llm_model)

        from audify.prompts.manager import PromptManager
        from audify.prompts.tasks import TaskRegistry

        manager = PromptManager()
        prompt = manager.get_prompt(
            task=self.task or "audiobook",
            prompt_file=self.prompt_file,
        )
        task_config = TaskRegistry.get(self.task or "audiobook")
        llm_params = task_config.get_llm_params() if task_config else {}

        audiobook_script = llm_client.generate_script(
            text=cleaned_content,
            prompt=prompt,
            language=self.language,
            **llm_params,
        )

        if self.save_text:
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(audiobook_script)

        return audiobook_script

    def _clean_text_for_audiobook(self, text: str) -> str:
        return clean_text_for_audiobook(text)

    def create_m4b(self) -> None:
        """Assembles the processed files into the finished audio."""
        self.progress.set_phase("Combining")
        logger.info("Starting M4B creation process for directory audiobook...")

        tracks = episode_tracks(self.episodes_path, self.chapter_titles)
        if not tracks:
            logger.error("No episode MP3 files found to create M4B.")
            return

        assembled = assemble_audio(
            AssemblyRequest(
                tracks=tracks,
                work_dir=self.audiobook_path,
                name=str(self.file_name),
                # The folder's name is all this audio has: it names the
                # output so a player shows one album and plays it in order.
                tags=folder_tags(self.title),
                max_part_hours=self.settings.max_part_hours,
            )
        )
        self.m4b_outputs = list(assembled.parts)

    def synthesize(self) -> Path:
        """Main synthesis method - processes all files in directory."""
        try:
            self.progress.start()
            self.progress.set_phase("Reading")
            logger.info(
                f"Starting directory audiobook creation for: {self.directory_path.name}"
            )

            # Get all supported files
            files = self._get_supported_files()

            if not files:
                logger.error("No supported files found in directory")
                return self.audiobook_path

            # Text files go straight to the LLM and then to TTS here, without
            # a per-file creator, so check the TTS backend once up front.
            # Process-only runs never synthesize and skip it.
            if self.mode != "process" and not _env_flag(
                "AUDIFY_SKIP_TTS_PREFLIGHT", default=False
            ):
                verify_tts_ready(
                    self.tts_synthesizer._get_tts_config(),
                    self.tts_provider,
                    self.task or "audiobook",
                )

            if self.confirm:
                self.progress.stop()  # Stop spinner before showing confirmation
                prompt = (
                    f"Process {len(files)} files from directory "
                    f"'{self.directory_path.name}'? (y/N): "
                )
                response = input(prompt)
                if response.lower() not in ["y", "yes"]:
                    logger.info("Directory audiobook creation cancelled by user.")
                    return self.audiobook_path
                self.progress.start()  # Restart spinner after user confirms

            # Process each file
            for i, file_path in enumerate(files, start=1):
                self.progress.set_phase("Processing")
                episode_path = self._process_single_file(file_path, i)
                if episode_path and episode_path.exists():
                    self.episode_paths.append(episode_path)
                    logger.info(
                        f"Successfully processed file {i}/{len(files)}: "
                        f"{file_path.name}"
                    )
                else:
                    logger.warning(
                        f"Failed to process file {i}/{len(files)}: {file_path.name}"
                    )

            if self.episode_paths:
                logger.info(
                    f"Directory audiobook processing complete with "
                    f"{len(self.episode_paths)} episodes"
                )
                # Create M4B from all episodes
                self.create_m4b()
                return self.audiobook_path
            else:
                logger.error("No episodes were created successfully")
                return self.audiobook_path
        finally:
            self.progress.stop()
