import json
import os
import re
from pathlib import Path
from typing import Any, List, Optional, Union

from bs4 import BeautifulSoup
from ebooklib import epub
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
from rich.progress import track

from audify.library.catalogue import (
    enrich_from_catalogues,
    fetch_cover,
    lookup_enabled,
)
from audify.library.identity import (
    ItemIdentity,
    book_key_from_epub,
    book_key_from_text,
    epub_spine_text,
)
from audify.library.inference import infer_text_fields
from audify.library.metadata import (
    BookMetadata,
    book_metadata_from_epub,
    book_metadata_from_pdf,
    narrator_label,
    normalize_language,
)
from audify.library.override import OVERRIDE_FILE, apply_override, load_override
from audify.library.publish import (
    ChapterMark,
    SelectionConflict,
    check_separate,
    publish_library_item,
    resolve_library_root,
)
from audify.library.rendition import (
    apply_rendition,
    rendition_kind,
    translation_target,
)
from audify.library.translation import (
    TitleTranslator,
    translate_metadata,
    translation_cache_path,
)
from audify.readers.ebook import EpubReader
from audify.readers.pdf import PdfReader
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
    DEFAULT_TTS_PROVIDER,
    MAX_PART_HOURS,
    OLLAMA_API_BASE_URL,
    OLLAMA_DEFAULT_MODEL,
    OUTPUT_BASE_DIR,
    TTS_MODEL,
)
from audify.utils.logging_utils import get_logger
from audify.utils.m4b_builder import (
    append_chapter_metadata,
    assemble_m4b,
    write_metadata_header,
)
from audify.utils.progress import ProgressIndicator
from audify.utils.prompts import AUDIOBOOK_PROMPT
from audify.utils.text import break_text_into_sentences, clean_text, get_file_name_title
from audify.verification_integration import (
    check_chapter_during_synthesis,
    verify_complete_audiobook,
)

_DEFAULT_LLM_PARAMS = {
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

# Below this many words a chapter is treated as suspiciously short: too thin
# to be worth an LLM pass, and worth flagging in the word-count table.
_MIN_CHAPTER_WORDS = 200

logger = get_logger(__name__)


def _env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean flag from environment variables."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _episode_number(mp3_file: Path, fallback: int) -> int:
    """The number in ``episode_<n>.mp3``, or *fallback* when it has none.

    Chapter titles and markers are keyed by the episode number, not by the
    position of the file in the folder listing, so a run that lost an episode
    does not move every later chapter onto the previous chapter's title.
    """
    try:
        return int(mp3_file.stem.split("_")[1])
    except (IndexError, ValueError):
        logger.warning(
            f"{mp3_file.name} carries no episode number; "
            f"using its position ({fallback}) instead."
        )
        return fallback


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

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


class LLMClient:
    """Client for interacting with LLM services (Ollama or commercial APIs)."""

    def __init__(
        self, base_url: str = OLLAMA_API_BASE_URL, model: str = OLLAMA_DEFAULT_MODEL
    ):
        """Initialize LLM client.

        Args:
            base_url: Base URL for Ollama API (ignored for commercial APIs)
            model: Model name. Use 'api:model_name' for commercial APIs
                (e.g., 'api:deepseek/deepseek-chat')
        """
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
    # Number of M4B parts in the current run; None until a long book is split.
    _chunk_count: Optional[int] = None
    # Finished M4B files (one, or every Part) and the published Library item.
    m4b_outputs: List[Path] = []
    library_root: Optional[Path] = None
    published_item: Optional[Path] = None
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
        path: str | Path,
        language: Optional[str] = None,
        voice: str = "af_bella",
        model_name: str = TTS_MODEL,
        translate: Optional[str] = None,
        save_text: bool = True,  # Default to True for audiobook scripts
        llm_base_url: str = OLLAMA_API_BASE_URL,
        llm_model: str = OLLAMA_DEFAULT_MODEL,
        max_chapters: Optional[int] = None,
        confirm: bool = True,
        output_dir: Optional[str | Path] = None,
        tts_provider: Optional[str] = None,
        llm_config: Optional[Union[OllamaAPIConfig, CommercialAPIConfig]] = None,
        task: Optional[str] = None,
        prompt_file: Optional[str | Path] = None,
        mode: str = "full",
        warn_stop: bool = False,
        fidelity_check: bool = False,
        library_root: Optional[str | Path] = None,
        chapter_selection: Optional[list[int]] = None,
        replace_item: bool = False,
    ):
        self.reader: Union[EpubReader, PdfReader]
        file_path = Path(path)
        if llm_config is None and llm_model:
            if llm_model.startswith("api:"):
                llm_config = CommercialAPIConfig(model=llm_model[4:])
            else:
                llm_config = OllamaAPIConfig(base_url=llm_base_url, model=llm_model)
        if file_path.suffix.lower() == ".epub":
            self.reader = EpubReader(path, llm_config=llm_config)
            detected_language = self.reader.get_language()
            self.title = self.reader.title
        elif file_path.suffix.lower() == ".pdf":
            self.reader = PdfReader(path)
            detected_language = "en"
            self.title = file_path.stem
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        if mode not in ("full", "process", "synthesize"):
            raise ValueError(
                f"Invalid mode '{mode}': expected 'full', 'process', or 'synthesize'"
            )
        self.mode = mode

        self.language = language if language else detected_language
        self.resolved_language = self.language
        if not self.language:
            raise ValueError(
                "Language must be provided or detectable from the file metadata."
            )

        self.output_base_dir = Path(output_dir or OUTPUT_BASE_DIR).resolve()
        if not self.output_base_dir.exists():
            self.output_base_dir.mkdir(parents=True, exist_ok=True)
        self.library_root = resolve_library_root(library_root)
        if self.library_root is not None:
            check_separate(self.library_root, self.output_base_dir)
        # Re-publish over a Library item made from other chapters.
        self.replace_item = replace_item

        self.audiobook_title = f"Audiobook - {self.title}"
        self.file_name = Path(get_file_name_title(file_path.stem))
        # 1-based chapter numbers to narrate (from --chapters); None means all.
        # Set before the paths: a selection gets its own output folder.
        self.chapter_selection = chapter_selection
        # The book's chapter number of each episode, set when chapters are
        # filtered; used to label the table of contents.
        self.source_chapter_numbers: Optional[List[int]] = None
        self._setup_paths(self.file_name)

        self.llm_client = LLMClient(llm_base_url, llm_model)
        self.llm_model = llm_model
        self.llm_base_url = llm_base_url
        self.max_chapters = max_chapters
        self.confirm = confirm
        self.warn_stop = warn_stop
        # Cycle-3 boundary-sampling fidelity check (issue #38). Opt-in: requires
        # the docker-compose STT service. ``stt_client`` may be injected for
        # tests; when None the fidelity node builds a WhisperSTTClient from env.
        self.fidelity_check = fidelity_check
        self.stt_client: Optional[object] = None
        self.progress = ProgressIndicator()

        # Resolve task prompt and LLM parameters
        self.task_name = task or "audiobook"
        self._prompt_file = prompt_file
        self._requires_llm = True
        self._resolve_task_prompt()

        # For audiobook task, always save scripts to enable resumability
        if self.task_name == "audiobook" and not save_text:
            logger.info(
                "Overriding save_text to True for audiobook task "
                "to enable resumability"
            )
            save_text = True

        super().__init__(
            path=path,
            language=self.language,
            voice=voice,
            model_name=model_name,
            translate=translate,
            save_text=save_text,
            tts_provider=tts_provider,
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
        self.book_metadata = self._build_book_metadata()

    def _build_book_metadata(self) -> BookMetadata:
        """Book metadata from the Source ebook, plus the Narrator.

        A PDF has no OPF: its info dictionary is read instead, with a
        file-name title when it has none; Metadata enrichment fills the rest.
        """
        narrators = [
            narrator_label(
                getattr(self, "tts_provider", DEFAULT_TTS_PROVIDER),
                getattr(self, "speaker", None),
                # The Kokoro-compatible API's model (--voice-model), which
                # names the real engine, e.g. Phonon through Ollama.
                model=getattr(self, "model_name", None),
            )
        ]
        reader_book = getattr(self.reader, "book", None)
        if isinstance(self.reader, EpubReader) and isinstance(
            reader_book, epub.EpubBook
        ):
            metadata = book_metadata_from_epub(reader_book, narrators=narrators)
        elif isinstance(self.reader, PdfReader):
            metadata = book_metadata_from_pdf(self.reader.path, narrators=narrators)
        else:
            metadata = BookMetadata(narrators=narrators)
        audiobook_path = getattr(self, "audiobook_path", None)
        if audiobook_path is not None:
            override = load_override(Path(audiobook_path) / OVERRIDE_FILE)
            if override:
                apply_override(metadata, override)
                logger.info(f"Applied metadata override: {', '.join(override)}")
        if not metadata.title:
            metadata.title = str(self.title)
            metadata.mark("filename", ["title"])
        if not metadata.language:
            metadata.language = self.language
            metadata.mark("audify", ["language"])
        self._enrich_from_catalogues(metadata)
        # One code per language in the library, whichever source set it.
        metadata.language = normalize_language(metadata.language)
        self.translation_target = translation_target(
            getattr(self, "translate", None), metadata.language
        )
        self.title_translator = self._make_title_translator()
        # Inferred fields are written in the language the item is in.
        self._infer_from_text(metadata, language=self.translation_target)
        if self.title_translator is not None:
            translate_metadata(metadata, self.title_translator)
        rendition = apply_rendition(
            metadata,
            task=getattr(self, "task_name", "audiobook"),
            requires_llm=getattr(self, "_requires_llm", True),
            translate_to=self.translation_target,
        )
        self.item_folder_title = rendition.folder_title
        self.include_ebook = rendition.include_ebook
        return rendition.metadata

    def _enrich_from_catalogues(self, metadata: BookMetadata) -> None:
        """Rung 1 of Metadata enrichment, for runs that publish to a library.

        Fills empty fields from public catalogues and, when the ebook has no
        cover, fetches one. Never fails the run.
        """
        if getattr(self, "library_root", None) is None or not lookup_enabled():
            return
        records = enrich_from_catalogues(metadata)
        audiobook_path = getattr(self, "audiobook_path", None)
        if getattr(self, "cover_image_path", None) is None and audiobook_path:
            cover = fetch_cover(records, Path(audiobook_path) / "cover.catalogue.jpg")
            if cover is not None:
                self.cover_image_path = cover
                metadata.provenance["cover"] = records[0].source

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

    def _infer_from_text(
        self, metadata: BookMetadata, language: Optional[str] = None
    ) -> None:
        """Rung 2 of Metadata enrichment: Text-derivable fields from the LLM.

        Runs after the catalogues, for runs that publish to a library, and
        never fails the run. *language* is the output language when it is
        not the book's own (a Translated rendition).
        """
        llm_client = getattr(self, "llm_client", None)
        if (
            getattr(self, "library_root", None) is None
            or not lookup_enabled()
            or llm_client is None
        ):
            return
        try:
            if isinstance(self.reader, PdfReader):
                text = self.reader.cleaned_text
            else:
                text = epub_spine_text(self.reader.book)
        except Exception as e:
            logger.info(f"Skipping LLM metadata inference: no book text ({e}).")
            return

        def generate(system_prompt: str, user_prompt: str) -> str:
            # The config directly, not generate_script: its text cleaning
            # would mangle the JSON reply.
            return llm_client.config.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                **_DEFAULT_LLM_PARAMS,
            )

        infer_text_fields(metadata, text, generate, language=language)

    def _book_tags(
        self, track: Optional[int] = None, total_tracks: Optional[int] = None
    ) -> dict:
        """Global M4B tags for this book (empty when no metadata exists)."""
        metadata = getattr(self, "book_metadata", None)
        if not isinstance(metadata, BookMetadata):
            return {}
        return metadata.m4b_tags(track=track, total_tracks=total_tracks)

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
        episodes_path = getattr(self, "episodes_path", None)
        if episodes_path is not None:
            episode_mp3_path = episodes_path / f"episode_{chapter_number:03d}.mp3"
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

        if getattr(self, "_requires_llm", True) is False:
            task_name = getattr(self, "task_name", "unknown")
            logger.info(
                f"Skipping LLM for task '{task_name}', using cleaned text directly"
            )
            audiobook_script = cleaned_text
        elif len(cleaned_text.split()) < _MIN_CHAPTER_WORDS:
            logger.warning(
                f"Chapter {chapter_number} has very little text after cleaning. "
                "The generated audiobook may be very short."
            )
            audiobook_script = cleaned_text
        else:
            source_lang = language or getattr(self, "language", "en")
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
            src_lang = getattr(self, "language", None) or getattr(
                self, "resolved_language", None
            )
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

    def _initialize_metadata_file(self) -> None:
        """Writes the initial header to the FFmpeg metadata file."""
        self.metadata_path = self.audiobook_path / "chapters.txt"
        write_metadata_header(self.metadata_path, self._book_tags())

    def _calculate_total_duration(self, mp3_files: List[Path]) -> float:
        """Calculate total duration of MP3 files in seconds."""
        total_duration = 0.0
        for mp3_file in mp3_files:
            try:
                duration = AudioProcessor.get_duration(str(mp3_file))
                total_duration += duration
            except Exception as e:
                logger.warning(f"Could not get duration for {mp3_file}: {e}")
        return total_duration

    def _log_episode_metadata(
        self,
        episode_number: int,
        start_time_ms: int,
        duration_s: float,
        chapter_title: Optional[str] = None,
    ) -> int:
        """Appends episode metadata to the FFmpeg metadata file."""
        title = chapter_title or f"Episode {episode_number}"
        return append_chapter_metadata(
            self.metadata_path, title, start_time_ms, duration_s
        )

    def _split_episodes_by_duration(
        self, episode_mp3_files: List[Path], max_hours: float = MAX_PART_HOURS
    ) -> List[List[Path]]:
        """Split episode MP3 files into chunks with maximum duration in hours."""
        return AudioProcessor.split_audio_by_duration(episode_mp3_files, max_hours)

    def _create_temp_m4b_for_chunk(
        self, chunk_files: List[Path], chunk_index: int
    ) -> Path:
        """Create a temporary M4B file for a specific chunk of episodes."""
        chunk_temp_path = (
            self.audiobook_path / f"{self.file_name}_part{chunk_index + 1}.tmp.m4b"
        )

        if chunk_temp_path.exists():
            logger.info(
                f"Temporary M4B for chunk {chunk_index + 1} already exists: "
                f"{chunk_temp_path}"
            )
            return chunk_temp_path

        logger.info(
            f"Combining {len(chunk_files)} episode MP3s for chunk {chunk_index + 1}..."
        )
        AudioProcessor.combine_audio_files(
            chunk_files,
            chunk_temp_path,
            output_format="mp4",
            description=f"Combining Chunk {chunk_index + 1}",
        )
        return chunk_temp_path

    def _create_metadata_for_chunk(
        self, chunk_files: List[Path], chunk_index: int
    ) -> Path:
        """Create a metadata file for a specific chunk."""
        chunk_metadata_path = (
            self.audiobook_path / f"chapters_part{chunk_index + 1}.txt"
        )
        logger.info(
            f"Creating metadata file for chunk {chunk_index + 1}: {chunk_metadata_path}"
        )
        write_metadata_header(
            chunk_metadata_path,
            self._book_tags(track=chunk_index + 1, total_tracks=self._chunk_count),
        )
        current_start_ms = 0
        titles = self.published_chapter_titles()
        for mp3_file in chunk_files:
            try:
                # Extract episode number from filename: episode_<number>.mp3
                episode_num = int(mp3_file.stem.split("_")[1])
                duration = AudioProcessor.get_duration(str(mp3_file))
                if duration > 0:
                    # Use chapter title if available, otherwise "Episode X"
                    chapter_title = (
                        titles[episode_num - 1]
                        if (episode_num - 1) < len(titles)
                        else None
                    )
                    title = chapter_title or f"Episode {episode_num}"
                    current_start_ms = append_chapter_metadata(
                        chunk_metadata_path,
                        title,
                        current_start_ms,
                        duration,
                    )
            except Exception as e:
                logger.warning(f"Could not process metadata for {mp3_file}: {e}")
        return chunk_metadata_path

    def create_m4b(self) -> None:
        """Combines audiobook episodes into M4B audiobook file."""
        self.progress.set_phase("Combining")
        logger.info("Starting M4B creation process for audiobook...")

        episode_mp3_files = sorted(self.episodes_path.glob("episode_*.mp3"))
        if not episode_mp3_files:
            logger.error("No episode MP3 files found to create M4B.")
            return

        self.temp_m4b_path = self.audiobook_path / f"{self.file_name}.tmp.m4b"
        self.final_m4b_path = self.audiobook_path / f"{self.file_name}.m4b"

        total_duration_hours = self._calculate_total_duration(episode_mp3_files) / 3600
        logger.info(f"Total audiobook duration: {total_duration_hours:.2f} hours")

        # M4B/MP4 with AAC at 64 kbps can technically hold well over a hundred
        # hours, but ~15h is the practical ceiling across common audiobook
        # players. Only split when above 14h to leave a small safety margin.
        if total_duration_hours <= MAX_PART_HOURS:
            logger.info("Creating single M4B file (duration <= 14 hours)")
            self._initialize_metadata_file()
            self._create_single_m4b(episode_mp3_files)
            if self.final_m4b_path.exists():
                self.m4b_outputs = [self.final_m4b_path]
        else:
            logger.info(
                f"Duration ({total_duration_hours:.2f}h) exceeds 14 hours, "
                f"splitting into multiple M4B files for player compatibility"
            )
            chunks = self._split_episodes_by_duration(
                episode_mp3_files, max_hours=MAX_PART_HOURS
            )
            logger.info(f"Split into {len(chunks)} chunks")
            self._chunk_count = len(chunks)
            parts: List[Path] = []

            for chunk_index, chunk_files in enumerate(chunks):
                chunk_duration = self._calculate_total_duration(chunk_files) / 3600
                logger.info(
                    f"Processing chunk {chunk_index + 1}/{len(chunks)} "
                    f"({len(chunk_files)} episodes, {chunk_duration:.2f}h)"
                )

                chunk_temp_path = self._create_temp_m4b_for_chunk(
                    chunk_files, chunk_index
                )
                if not chunk_temp_path.exists():
                    logger.error(
                        f"Failed to create temporary M4B for chunk {chunk_index + 1}"
                    )
                    continue

                chunk_metadata_path = self._create_metadata_for_chunk(
                    chunk_files, chunk_index
                )
                chunk_final_path = (
                    self.audiobook_path / f"{self.file_name}_part{chunk_index + 1}.m4b"
                )
                logger.info(
                    f"Creating final M4B for chunk {chunk_index + 1}: "
                    f"{chunk_final_path}"
                )
                try:
                    assemble_m4b(
                        chunk_temp_path,
                        chunk_metadata_path,
                        chunk_final_path,
                        getattr(self, "cover_image_path", None),
                    )
                    chunk_metadata_path.unlink(missing_ok=True)
                    parts.append(chunk_final_path)
                except Exception as e:
                    logger.error(
                        f"M4B creation failed for chunk {chunk_index + 1}: {e}"
                    )

            logger.info(f"Created {len(chunks)} M4B files for long audiobook")
            # A book with a missing Part is not a complete Library item.
            self.m4b_outputs = parts if len(parts) == len(chunks) else []

        self._publish_library_item()

    def _whole_book_chapters(self) -> List[ChapterMark]:
        """One chapter per episode, with offsets running across every Part.

        Parts are cut at episode boundaries in episode order, so the
        cumulative episode durations are also the offsets within the whole
        book, whichever Part an episode ended up in.
        """
        episodes_path = getattr(self, "episodes_path", None)
        if episodes_path is None:
            return []
        marks: List[ChapterMark] = []
        start = 0.0
        published = self.published_chapter_titles()
        for mp3_file in sorted(Path(episodes_path).glob("episode_*.mp3")):
            try:
                duration = AudioProcessor.get_duration(str(mp3_file))
                number = int(mp3_file.stem.split("_")[1])
            except Exception as e:
                logger.warning(f"Skipping {mp3_file.name} in the chapter list: {e}")
                continue
            if duration <= 0:
                continue
            titles = published
            title = (titles[number - 1] if 0 < number <= len(titles) else None) or (
                f"Episode {number}"
            )
            marks.append(ChapterMark(title, start, start + duration))
            start += duration
        return marks

    def _item_identity(self) -> Optional[ItemIdentity]:
        """Book key plus rendition kind, or None when the key cannot be made."""
        try:
            if isinstance(self.reader, PdfReader):
                key = book_key_from_text(self.reader.cleaned_text)
            else:
                key = book_key_from_epub(self.path)
        except Exception as e:
            logger.warning(f"Could not compute the Book key: {e}")
            return None
        return ItemIdentity(
            book_key=key,
            task=rendition_kind(getattr(self, "task_name", "audiobook")),
            # Same rule as the folder suffix (see translation_target).
            language=getattr(
                self, "translation_target", getattr(self, "translate", None)
            )
            or None,
        )

    def _publish_library_item(self) -> Optional[Path]:
        """Publish the finished book into the Library root, when one is set.

        The M4B stays in the Work directory either way, so a publishing
        failure is logged rather than raised: the run's output is not lost.
        """
        library_root = getattr(self, "library_root", None)
        outputs = getattr(self, "m4b_outputs", [])
        if library_root is None:
            return None
        if not outputs:
            logger.error("No complete M4B output; nothing published to the library.")
            return None
        ebook = self.path if getattr(self, "include_ebook", True) else None
        try:
            item = publish_library_item(
                library_root,
                self.book_metadata,
                outputs,
                source_ebook=ebook,
                cover=getattr(self, "cover_image_path", None),
                chapters=self._whole_book_chapters(),
                identity=self._item_identity(),
                folder_title=getattr(self, "item_folder_title", None),
                manifest_extra={"provenance": dict(self.book_metadata.provenance)},
                selection=selection_label(
                    getattr(self, "chapter_selection", None),
                    getattr(self, "max_chapters", None),
                ),
                replace=getattr(self, "replace_item", False),
            )
        except SelectionConflict as e:
            logger.error(
                f"{e}. Not replacing it; pass --replace-item to replace it. "
                f"The M4B stays in {', '.join(str(p.parent) for p in outputs)}."
            )
            return None
        except FileExistsError as e:
            logger.error(f"{e}. Not overwriting it.")
            return None
        except Exception as e:
            logger.error(f"Publishing the Library item failed: {e}", exc_info=True)
            return None
        self.published_item = item
        return item

    def _create_single_m4b(self, episode_mp3_files: List[Path]) -> None:
        """Create a single M4B file from all audiobook episodes."""
        if not self.temp_m4b_path.exists():
            logger.info(f"Combining {len(episode_mp3_files)} episode MP3s...")
            combined_audio = AudioSegment.empty()
            current_start_time_ms = 0
            titles = self.published_chapter_titles()

            for i, mp3_file in enumerate(
                track(episode_mp3_files, description="Combining Episodes")
            ):
                try:
                    # Parsed before the audio is appended, so a file without a
                    # number keeps its chapter entry and its offset.
                    episode_number = _episode_number(mp3_file, i + 1)
                    audio = AudioSegment.from_mp3(mp3_file)
                    combined_audio += audio
                    duration_s = len(audio) / 1000.0
                    current_start_time_ms = self._log_episode_metadata(
                        episode_number,
                        current_start_time_ms,
                        duration_s,
                        chapter_title=(
                            titles[episode_number - 1]
                            if 0 < episode_number <= len(titles)
                            else None
                        ),
                    )
                except CouldntDecodeError:
                    logger.error(
                        f"Could not decode episode file: {mp3_file}, skipping."
                    )
                except Exception as e:
                    logger.error(
                        f"Error processing episode file {mp3_file}: {e}, skipping.",
                        exc_info=True,
                    )

            if len(combined_audio) == 0:
                logger.error("Combined audio is empty. Cannot create M4B.")
                return

            logger.info(
                f"Exporting combined audio to temporary M4B: {self.temp_m4b_path}"
            )
            try:
                combined_audio.export(
                    self.temp_m4b_path, format="mp4", codec="aac", bitrate="64k"
                )
            except Exception as e:
                logger.error(f"Failed to export temporary M4B file: {e}", exc_info=True)
                self.temp_m4b_path.unlink(missing_ok=True)
                raise
        else:
            logger.info(
                f"Temporary M4B already exists: {self.temp_m4b_path}. Skipping."
            )

        logger.info("Adding metadata and cover image using FFmpeg...")
        assemble_m4b(
            self.temp_m4b_path,
            self.metadata_path,
            self.final_m4b_path,
            getattr(self, "cover_image_path", None),
        )
        logger.info(f"M4B audiobook created: {self.final_m4b_path}")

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

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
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

    def __init__(
        self,
        directory_path: str | Path,
        language: str = "en",
        voice: str = "af_bella",
        model_name: str = TTS_MODEL,
        translate: Optional[str] = None,
        save_text: bool = True,
        llm_base_url: str = OLLAMA_API_BASE_URL,
        llm_model: str = OLLAMA_DEFAULT_MODEL,
        confirm: bool = True,
        output_dir: Optional[str | Path] = None,
        tts_provider: Optional[str] = None,
        task: Optional[str] = None,
        prompt_file: Optional[str | Path] = None,
        mode: str = "full",
        warn_stop: bool = False,
    ):
        self.directory_path = Path(directory_path)
        if not self.directory_path.is_dir():
            raise ValueError(f"Path is not a directory: {directory_path}")

        if mode not in ("full", "process", "synthesize"):
            raise ValueError(
                f"Invalid mode '{mode}': expected 'full', 'process', or 'synthesize'"
            )
        self.mode = mode

        self.language = language
        self.voice = voice
        self.model_name = model_name
        self.translate = translate
        self.save_text = save_text
        self.llm_base_url = llm_base_url
        self.llm_model = llm_model
        self.confirm = confirm
        self.warn_stop = warn_stop
        self.tts_provider = tts_provider or DEFAULT_TTS_PROVIDER
        self.task = task
        self.prompt_file = prompt_file
        self.progress = ProgressIndicator()

        # Setup output paths
        self.output_base_dir = Path(output_dir or OUTPUT_BASE_DIR).resolve()
        if not self.output_base_dir.exists():
            self.output_base_dir.mkdir(parents=True, exist_ok=True)

        # Create directory-specific title
        self.title = self.directory_path.name
        self.file_name = Path(get_file_name_title(self.title))
        self._setup_paths(self.file_name)

        # Initialize TTS synthesizer for titles
        from audify.text_to_speech import BaseSynthesizer

        self.tts_synthesizer = BaseSynthesizer(
            path=str(self.directory_path),
            language=self.language,
            voice=self.voice,
            model_name=self.model_name,
            translate=self.translate,
            save_text=False,
            tts_provider=self.tts_provider,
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

            if file_extension == ".epub":
                creator = AudiobookEpubCreator(
                    path=str(file_path),
                    language=self.language,
                    voice=self.voice,
                    model_name=self.model_name,
                    translate=self.translate,
                    save_text=self.save_text,
                    llm_base_url=self.llm_base_url,
                    llm_model=self.llm_model,
                    max_chapters=None,
                    confirm=False,
                    output_dir=self.audiobook_path / f"temp_{episode_number:03d}",
                    tts_provider=self.tts_provider,
                    task=self.task,
                    prompt_file=self.prompt_file,
                    mode=self.mode,
                )
            elif file_extension == ".pdf":
                creator = AudiobookPdfCreator(
                    path=str(file_path),
                    language=self.language,
                    voice=self.voice,
                    model_name=self.model_name,
                    translate=self.translate,
                    save_text=self.save_text,
                    llm_base_url=self.llm_base_url,
                    llm_model=self.llm_model,
                    confirm=False,
                    output_dir=self.audiobook_path / f"temp_{episode_number:03d}",
                    tts_provider=self.tts_provider,
                    task=self.task,
                    prompt_file=self.prompt_file,
                    mode=self.mode,
                )
            elif file_extension in [".txt", ".md"]:
                # For text files, create a simple episode
                return self._process_text_file(file_path, episode_number, article_title)
            else:
                logger.warning(f"Unsupported file format: {file_extension}")
                return None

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

    def _process_text_file(
        self, file_path: Path, episode_number: int, article_title: str
    ) -> Optional[Path]:
        """Process a text file and create an episode.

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

    def _initialize_metadata_file(self) -> None:
        """Writes the initial header to the FFmpeg metadata file."""
        self.metadata_path = self.audiobook_path / "chapters.txt"
        write_metadata_header(self.metadata_path)

    def _log_episode_metadata(
        self,
        episode_number: int,
        start_time_ms: int,
        duration_s: float,
        chapter_title: Optional[str] = None,
    ) -> int:
        """Appends episode metadata to the FFmpeg metadata file."""
        title = chapter_title or f"Episode {episode_number}"
        return append_chapter_metadata(
            self.metadata_path, title, start_time_ms, duration_s
        )

    def _calculate_total_duration(self, mp3_files: List[Path]) -> float:
        """Calculate total duration of MP3 files in seconds."""
        total_duration = 0.0
        for mp3_file in mp3_files:
            try:
                duration = AudioProcessor.get_duration(str(mp3_file))
                total_duration += duration
            except Exception as e:
                logger.warning(f"Could not get duration for {mp3_file}: {e}")
        return total_duration

    def _split_episodes_by_duration(
        self, episode_mp3_files: List[Path], max_hours: float = MAX_PART_HOURS
    ) -> List[List[Path]]:
        """Split episode MP3 files into chunks with maximum duration in hours."""
        return AudioProcessor.split_audio_by_duration(episode_mp3_files, max_hours)

    def _create_temp_m4b_for_chunk(
        self, chunk_files: List[Path], chunk_index: int
    ) -> Path:
        """Create a temporary M4B file for a specific chunk of episodes."""
        chunk_temp_path = (
            self.audiobook_path / f"{self.file_name}_part{chunk_index + 1}.tmp.m4b"
        )

        if chunk_temp_path.exists():
            logger.info(
                f"Temporary M4B for chunk {chunk_index + 1} already exists: "
                f"{chunk_temp_path}"
            )
            return chunk_temp_path

        logger.info(
            f"Combining {len(chunk_files)} episode MP3s for chunk {chunk_index + 1}..."
        )
        AudioProcessor.combine_audio_files(
            chunk_files,
            chunk_temp_path,
            output_format="mp4",
            description=f"Combining Chunk {chunk_index + 1}",
        )
        return chunk_temp_path

    def _create_metadata_for_chunk(
        self, chunk_files: List[Path], chunk_index: int
    ) -> Path:
        """Create a metadata file for a specific chunk."""
        chunk_metadata_path = (
            self.audiobook_path / f"chapters_part{chunk_index + 1}.txt"
        )
        logger.info(
            f"Creating metadata file for chunk {chunk_index + 1}: {chunk_metadata_path}"
        )
        write_metadata_header(chunk_metadata_path)
        current_start_ms = 0
        for mp3_file in chunk_files:
            try:
                # Extract episode number from filename: episode_<number>.mp3
                episode_num = int(mp3_file.stem.split("_")[1])
                duration = AudioProcessor.get_duration(str(mp3_file))
                if duration > 0:
                    # Use chapter title if available, otherwise "Episode X"
                    chapter_title = (
                        self.chapter_titles[episode_num - 1]
                        if (episode_num - 1) < len(self.chapter_titles)
                        else None
                    )
                    title = chapter_title or f"Episode {episode_num}"
                    current_start_ms = append_chapter_metadata(
                        chunk_metadata_path,
                        title,
                        current_start_ms,
                        duration,
                    )
            except Exception as e:
                logger.warning(f"Could not process metadata for {mp3_file}: {e}")
        return chunk_metadata_path

    def create_m4b(self) -> None:
        """Combines episodes into M4B audiobook file."""
        self.progress.set_phase("Combining")
        logger.info("Starting M4B creation process for directory audiobook...")

        # Get all episode MP3 files
        episode_mp3_files = sorted(self.episodes_path.glob("episode_*.mp3"))

        if not episode_mp3_files:
            logger.error("No episode MP3 files found to create M4B.")
            return

        # Set up paths for M4B creation (used for single M4B case)
        self.temp_m4b_path = self.audiobook_path / f"{self.file_name}.tmp.m4b"
        self.final_m4b_path = self.audiobook_path / f"{self.file_name}.m4b"

        total_duration_hours = self._calculate_total_duration(episode_mp3_files) / 3600
        logger.info(f"Total audiobook duration: {total_duration_hours:.2f} hours")

        # M4B/MP4 with AAC at 64 kbps can technically hold well over a hundred
        # hours, but ~15h is the practical ceiling across common audiobook
        # players. Only split when above 14h to leave a small safety margin.
        if total_duration_hours <= MAX_PART_HOURS:
            logger.info("Creating single M4B file (duration <= 14 hours)")
            self._initialize_metadata_file()
            self._create_single_m4b(episode_mp3_files)
        else:
            logger.info(
                f"Duration ({total_duration_hours:.2f}h) exceeds 14 hours, "
                f"splitting into multiple M4B files for player compatibility"
            )
            chunks = self._split_episodes_by_duration(
                episode_mp3_files, max_hours=MAX_PART_HOURS
            )
            logger.info(f"Split into {len(chunks)} chunks")

            for chunk_index, chunk_files in enumerate(chunks):
                chunk_duration = self._calculate_total_duration(chunk_files) / 3600
                logger.info(
                    f"Processing chunk {chunk_index + 1}/{len(chunks)} "
                    f"({len(chunk_files)} episodes, {chunk_duration:.2f}h)"
                )

                chunk_temp_path = self._create_temp_m4b_for_chunk(
                    chunk_files, chunk_index
                )
                if not chunk_temp_path.exists():
                    logger.error(
                        f"Failed to create temporary M4B for chunk {chunk_index + 1}"
                    )
                    continue

                chunk_metadata_path = self._create_metadata_for_chunk(
                    chunk_files, chunk_index
                )
                chunk_final_path = (
                    self.audiobook_path / f"{self.file_name}_part{chunk_index + 1}.m4b"
                )
                logger.info(
                    f"Creating final M4B for chunk {chunk_index + 1}: "
                    f"{chunk_final_path}"
                )
                try:
                    assemble_m4b(
                        chunk_temp_path,
                        chunk_metadata_path,
                        chunk_final_path,
                        None,  # No cover image for directory audiobooks
                    )
                    chunk_metadata_path.unlink(missing_ok=True)
                except Exception as e:
                    logger.error(
                        f"M4B creation failed for chunk {chunk_index + 1}: {e}"
                    )

            logger.info(f"Created {len(chunks)} M4B files for long audiobook")

    def _create_single_m4b(self, episode_mp3_files: List[Path]) -> None:
        """Create a single M4B file from all episodes."""
        if not self.temp_m4b_path.exists():
            logger.info(f"Combining {len(episode_mp3_files)} episode MP3s...")
            combined_audio = AudioSegment.empty()
            current_start_time_ms = 0

            for i, mp3_file in enumerate(
                track(episode_mp3_files, description="Combining Episodes")
            ):
                try:
                    audio = AudioSegment.from_mp3(mp3_file)
                    combined_audio += audio
                    # Log metadata for this episode
                    duration_s = len(audio) / 1000.0
                    episode_number = i + 1
                    current_start_time_ms = self._log_episode_metadata(
                        episode_number,
                        current_start_time_ms,
                        duration_s,
                        chapter_title=self.chapter_titles[i]
                        if i < len(self.chapter_titles)
                        else None,
                    )

                except CouldntDecodeError:
                    logger.error(
                        f"Could not decode episode file: {mp3_file}, skipping."
                    )
                except Exception as e:
                    logger.error(
                        f"Error processing episode file {mp3_file}: {e}, skipping.",
                        exc_info=True,
                    )

            if len(combined_audio) == 0:
                logger.error("Combined audio is empty. Cannot create M4B.")
                return

            logger.info(
                f"Exporting combined audio to temporary M4B: {self.temp_m4b_path}"
            )
            try:
                combined_audio.export(
                    self.temp_m4b_path, format="mp4", codec="aac", bitrate="64k"
                )
            except Exception as e:
                logger.error(f"Failed to export temporary M4B file: {e}", exc_info=True)
                self.temp_m4b_path.unlink(missing_ok=True)
                raise
        else:
            logger.info(
                f"Temporary M4B file already exists: {self.temp_m4b_path}. "
                "Skipping combination."
            )

        logger.info("Adding metadata using FFmpeg...")
        assemble_m4b(
            self.temp_m4b_path,
            self.metadata_path,
            self.final_m4b_path,
            cover_image=None,
        )
        logger.info(f"M4B audiobook created: {self.final_m4b_path}")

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
