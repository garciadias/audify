"""The settings of one run: the defaults table and every rule between them."""

from pathlib import Path

import pytest

from audify.run_settings import (
    CLI_DEFAULT_VOICE,
    NoDelivery,
    PublishTo,
    RunSettings,
)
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


@pytest.fixture
def book(tmp_path: Path) -> Path:
    """A source path; nothing here reads the file."""
    path = tmp_path / "book.epub"
    path.write_bytes(b"")
    return path


class TestDefaults:
    """What a run gets when the entry point was told nothing else."""

    def test_for_book_defaults(self, book: Path) -> None:
        settings = RunSettings.for_book(book)

        assert settings.source == book
        assert settings.work_dir == Path(OUTPUT_BASE_DIR).resolve()
        assert settings.narration.voice == CLI_DEFAULT_VOICE
        assert settings.narration.tts_provider == tts_provider_default()
        assert settings.narration.voice_model == tts_model_default()
        assert settings.narration.tts_api_base_url == tts_api_base_url_default()
        assert settings.narration.language is None
        assert settings.scripting.task == "audiobook"
        assert settings.scripting.llm_base_url == ollama_api_base_url_default()
        assert settings.scripting.llm_model == ollama_model_default()
        assert settings.scripting.save_text is True
        assert settings.scope == type(settings.scope)()
        assert settings.mode == "full"
        assert settings.max_part_hours == MAX_PART_HOURS
        assert settings.checks.confirm is True
        assert settings.checks.use_graph is False
        assert settings.checks.fidelity_check is False
        assert settings.checks.warn_stop is False
        assert settings.checks.stt_base_url == stt_base_url_default()
        assert settings.checks.mojibake_threshold == mojibake_threshold_default()
        assert (
            settings.checks.nonword_ratio_threshold
            == nonword_ratio_threshold_default()
        )

    def test_for_upload_shares_the_llm_and_provider_defaults(self, book: Path) -> None:
        upload = RunSettings.for_upload(book, work_dir=book.parent / "out")

        assert upload.narration.tts_provider == tts_provider_default()
        assert upload.narration.voice_model == tts_model_default()
        assert upload.narration.tts_api_base_url == tts_api_base_url_default()
        assert upload.scripting.llm_base_url == ollama_api_base_url_default()
        assert upload.scripting.llm_model == ollama_model_default()
        assert upload.scripting.task == "audiobook"
        assert upload.mode == "full"

    def test_an_upload_is_never_asked_a_question(self, book: Path) -> None:
        upload = RunSettings.for_upload(book, work_dir=book.parent / "out")

        assert upload.checks.confirm is False

    def test_the_two_edges_still_narrate_with_different_voices(
        self, book: Path
    ) -> None:
        """Today's behaviour, pinned until one default is chosen.

        The command line narrates with the voice its help text and the README
        document; the REST form falls back to the TTS layer's speaker. The
        same upload therefore gets a different Narrator depending on the door
        it came through.
        """
        from_cli = RunSettings.for_book(book)
        from_form = RunSettings.for_upload(book, work_dir=book.parent / "out")

        assert from_cli.narration.voice == "af_bella"
        assert from_form.narration.voice == DEFAULT_SPEAKER
        assert from_cli.narration.voice != from_form.narration.voice

    def test_the_confirmation_flag_is_inverted_once(self, book: Path) -> None:
        """``--confirm/-y`` means "skip the question"; the setting means "ask"."""
        skipped = RunSettings.for_book(book, skip_confirmation=True)
        asked = RunSettings.for_book(book, skip_confirmation=False)

        assert skipped.checks.confirm is False
        assert asked.checks.confirm is True

    def test_a_creator_keyword_run_gets_the_same_defaults(self, book: Path) -> None:
        """The entry points that still build creators keyword by keyword.

        They pass the creator's own vocabulary, where ``confirm`` already
        means "ask", so nothing is inverted for them.
        """
        from_keywords = RunSettings.from_options(book, confirm=False)
        from_cli = RunSettings.for_book(book, skip_confirmation=True)

        assert from_keywords == from_cli


class TestSettingsReadWhenTheRunStarts:
    """The per-run settings a machine's environment supplies the default for.

    Each used to be evaluated while audify was being imported, so exporting a
    variable from an application that had already imported audify, or from one
    test, changed nothing.
    """

    def test_the_speech_endpoint_and_model_are_read_now(
        self, book: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TTS_API_URL", "http://late:9/v1")
        monkeypatch.setenv("TTS_MODEL", "phonon")
        monkeypatch.setenv("TTS_PROVIDER", "openai")

        narration = RunSettings.for_book(book).narration

        assert narration.tts_api_base_url == "http://late:9/v1"
        assert narration.voice_model == "phonon"
        assert narration.tts_provider == "openai"

    def test_the_script_llm_is_read_now(
        self, book: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OLLAMA_API_URL", "http://late:11/v1")
        monkeypatch.setenv("OLLAMA_MODEL", "llama3.1")

        scripting = RunSettings.for_book(book).scripting

        assert scripting.llm_base_url == "http://late:11/v1"
        assert scripting.llm_model == "llama3.1"

    def test_the_check_services_and_thresholds_are_read_now(
        self, book: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("STT_BASE_URL", "http://late:8/")
        monkeypatch.setenv("MOJIBAKE_THRESHOLD", "0.42")
        monkeypatch.setenv("NONWORD_RATIO_THRESHOLD", "0.5")

        checks = RunSettings.for_book(book).checks

        assert checks.stt_base_url == "http://late:8/"
        assert checks.mojibake_threshold == pytest.approx(0.42)
        assert checks.nonword_ratio_threshold == pytest.approx(0.5)

    def test_an_upload_reads_them_too(
        self, book: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TTS_API_URL", "http://late:9/v1")

        upload = RunSettings.for_upload(book, work_dir=book.parent / "out")

        assert upload.narration.tts_api_base_url == "http://late:9/v1"

    def test_what_a_run_states_beats_the_environment(
        self, book: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TTS_MODEL", "phonon")

        settings = RunSettings.for_book(book, voice_model="kokoro")

        assert settings.narration.voice_model == "kokoro"


class TestValidation:
    """Rules that used to live at one edge each, or at none."""

    def test_an_unknown_mode_is_refused(self, book: Path) -> None:
        with pytest.raises(ValueError, match="Invalid mode 'turbo'"):
            RunSettings.for_book(book, mode="turbo")

    def test_every_mode_the_graph_dispatches_on_is_accepted(self, book: Path) -> None:
        for mode in ("full", "process", "synthesize"):
            assert RunSettings.for_book(book, mode=mode).mode == mode

    def test_a_library_root_inside_the_work_directory_is_refused(
        self, tmp_path: Path, book: Path
    ) -> None:
        with pytest.raises(ValueError, match="overlaps the work directory"):
            RunSettings.for_book(
                book,
                work_dir=tmp_path / "work",
                library_root=tmp_path / "work" / "library",
            )

    def test_a_chapter_selection_needs_an_epub(self, tmp_path: Path) -> None:
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"")

        with pytest.raises(ValueError, match="EPUB only"):
            RunSettings.for_book(pdf, chapter_selection=[2, 3])

    def test_a_chapter_limit_needs_an_epub(self, tmp_path: Path) -> None:
        """A PDF is one chapter, so there is nothing for a limit to cut."""
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"")

        with pytest.raises(ValueError, match="chapter limit applies to an EPUB"):
            RunSettings.for_book(pdf, max_chapters=5)

    def test_an_upload_with_a_chapter_selection_needs_an_epub(
        self, tmp_path: Path
    ) -> None:
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"")

        with pytest.raises(ValueError, match="EPUB uploads only"):
            RunSettings.for_upload(
                pdf, work_dir=tmp_path / "out", chapter_selection=[2, 3]
            )

    def test_the_fidelity_check_needs_the_graph(self, book: Path) -> None:
        with pytest.raises(ValueError, match="graph pipeline only"):
            RunSettings.for_book(book, fidelity_check=True)

        with_graph = RunSettings.for_book(book, fidelity_check=True, use_graph=True)
        assert with_graph.checks.fidelity_check is True

    def test_settings_cannot_be_changed_after_the_run_starts(self, book: Path) -> None:
        settings = RunSettings.for_book(book)

        with pytest.raises(AttributeError, match="cannot assign"):
            settings.mode = "process"  # type: ignore[misc]


class TestDelivery:
    """Whether the run publishes, and why not when it does not."""

    def test_no_library_root_means_nothing_is_published(self, book: Path) -> None:
        settings = RunSettings.for_book(book)

        assert isinstance(settings.delivery, NoDelivery)
        assert settings.publishes is False
        assert "Library root" in settings.delivery.reason

    def test_an_explicit_library_root_is_published_to(
        self, tmp_path: Path, book: Path
    ) -> None:
        settings = RunSettings.for_book(
            book,
            work_dir=tmp_path / "work",
            library_root=tmp_path / "library",
            replace_item=True,
        )

        assert settings.delivery == PublishTo(
            library_root=(tmp_path / "library").resolve(), replace_item=True
        )
        assert settings.publishes is True

    def test_the_configured_library_root_is_read_once_at_the_edge(
        self, tmp_path: Path, book: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AUDIFY_LIBRARY_ROOT", str(tmp_path / "configured"))

        settings = RunSettings.for_book(book, work_dir=tmp_path / "work")

        assert settings.delivery == PublishTo(
            library_root=(tmp_path / "configured").resolve(), replace_item=False
        )

    def test_an_explicit_root_beats_the_configured_one(
        self, tmp_path: Path, book: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AUDIFY_LIBRARY_ROOT", str(tmp_path / "configured"))

        settings = RunSettings.for_book(
            book, work_dir=tmp_path / "work", library_root=tmp_path / "asked"
        )

        assert settings.delivery == PublishTo(
            library_root=(tmp_path / "asked").resolve(), replace_item=False
        )

    def test_a_run_with_no_root_publishes_nothing(
        self, tmp_path: Path, book: Path
    ) -> None:
        """What the Library modules ask: does this run publish at all?"""
        publishing = RunSettings.for_book(
            book, work_dir=tmp_path / "work", library_root=tmp_path / "library"
        )
        local = RunSettings.for_book(book, work_dir=tmp_path / "work")

        assert publishing.publishes is True
        assert local.publishes is False

    def test_an_upload_publishes_only_where_the_request_says(
        self, tmp_path: Path, book: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A request cannot mean a root it cannot see.

        Anyone who can reach the API would otherwise write into the
        operator's library without asking for it.
        """
        monkeypatch.setenv("AUDIFY_LIBRARY_ROOT", str(tmp_path / "configured"))

        settings = RunSettings.for_upload(book, work_dir=tmp_path / "work")

        assert isinstance(settings.delivery, NoDelivery)
        assert settings.publishes is False

    def test_an_upload_that_names_a_root_publishes_there(
        self, tmp_path: Path, book: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AUDIFY_LIBRARY_ROOT", str(tmp_path / "configured"))

        settings = RunSettings.for_upload(
            book,
            work_dir=tmp_path / "work",
            library_root=tmp_path / "asked",
            replace_item=True,
        )

        assert settings.delivery == PublishTo(
            library_root=(tmp_path / "asked").resolve(), replace_item=True
        )


class TestEnrichment:
    """Whether the run may spend catalogue and LLM calls on its metadata."""

    def test_a_publishing_run_enriches_by_default(
        self, tmp_path: Path, book: Path
    ) -> None:
        settings = RunSettings.for_book(
            book, work_dir=tmp_path / "work", library_root=tmp_path / "library"
        )

        assert settings.enrich_metadata is None
        assert settings.enriches is True

    def test_a_run_that_publishes_nothing_does_not_enrich_by_default(
        self, tmp_path: Path, book: Path
    ) -> None:
        settings = RunSettings.for_book(book, work_dir=tmp_path / "work")

        assert settings.enriches is False

    def test_enrichment_can_be_asked_for_without_publishing(
        self, tmp_path: Path, book: Path
    ) -> None:
        """The two questions are separate: spend now, publish later."""
        settings = RunSettings.for_book(
            book, work_dir=tmp_path / "work", mode="process", enrich=True
        )

        assert settings.publishes is False
        assert settings.enriches is True

    def test_a_publishing_run_can_refuse_enrichment(
        self, tmp_path: Path, book: Path
    ) -> None:
        settings = RunSettings.for_book(
            book,
            work_dir=tmp_path / "work",
            library_root=tmp_path / "library",
            enrich=False,
        )

        assert settings.publishes is True
        assert settings.enriches is False


class TestScope:
    """The chapters the run asked for, as the Item manifest records them."""

    def test_the_whole_book_has_no_selection_label(self, book: Path) -> None:
        assert RunSettings.for_book(book).selection_label() is None

    def test_a_selection_is_labelled_canonically(self, book: Path) -> None:
        settings = RunSettings.for_book(book, chapter_selection=[9, 7, 8, 3])

        assert settings.selection_label() == "3,7-9"

    def test_a_chapter_limit_is_a_selection_too(self, book: Path) -> None:
        settings = RunSettings.for_book(book, max_chapters=3)

        assert settings.selection_label() == "1-3"


class TestInnerRun:
    """One file of a directory run is derived, not re-specified."""

    def test_it_keeps_the_directory_run_s_narration_and_task(
        self, tmp_path: Path, book: Path
    ) -> None:
        parent = RunSettings.for_book(
            book,
            work_dir=tmp_path / "work",
            voice="pf_dora",
            tts_provider="kokoro",
            task="podcast",
            translate="pt",
            mode="process",
            llm_model="api:deepseek/deepseek-chat",
        )

        inner = parent.inner_run(
            source=tmp_path / "article.epub", work_dir=tmp_path / "work" / "temp_001"
        )

        assert inner.narration == parent.narration
        assert inner.scripting == parent.scripting
        assert inner.mode == "process"

    def test_it_covers_the_whole_file_and_asks_nothing(
        self, tmp_path: Path, book: Path
    ) -> None:
        parent = RunSettings.for_book(
            book,
            work_dir=tmp_path / "work",
            chapter_selection=[2, 3],
            max_chapters=2,
            warn_stop=True,
        )

        inner = parent.inner_run(
            source=tmp_path / "article.epub", work_dir=tmp_path / "work" / "temp_001"
        )

        assert inner.source == tmp_path / "article.epub"
        assert inner.work_dir == (tmp_path / "work" / "temp_001").resolve()
        assert inner.scope.chapter_selection is None
        assert inner.scope.max_chapters is None
        assert inner.checks.confirm is False
        assert inner.checks.warn_stop is False

    def test_the_directory_run_s_settings_are_untouched(
        self, tmp_path: Path, book: Path
    ) -> None:
        parent = RunSettings.for_book(book, work_dir=tmp_path / "work", max_chapters=2)

        parent.inner_run(
            source=tmp_path / "article.epub", work_dir=tmp_path / "work" / "temp_001"
        )

        assert parent.source == book
        assert parent.scope.max_chapters == 2

    def test_one_file_of_a_folder_publishes_nothing(
        self, tmp_path: Path, book: Path
    ) -> None:
        """One file is a chapter of the directory run, not a book.

        Every file used to be published as a Library item of its own, which
        left N half finished books in the library and no item for the audio
        the run was asked for.
        """
        parent = RunSettings.for_book(
            book, work_dir=tmp_path / "work", library_root=tmp_path / "library"
        )

        inner = parent.inner_run(
            source=tmp_path / "article.epub", work_dir=tmp_path / "work" / "temp_001"
        )

        assert isinstance(inner.delivery, NoDelivery)
        assert inner.publishes is False
        assert "directory run" in inner.delivery.reason
        assert inner.enriches is False


class TestDirectoryRun:
    """A folder of files is narrated as one audiobook and published nowhere."""

    def test_it_publishes_nothing_even_with_a_configured_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AUDIFY_LIBRARY_ROOT", str(tmp_path / "configured"))
        folder = tmp_path / "articles"
        folder.mkdir()

        settings = RunSettings.for_directory(folder, work_dir=tmp_path / "work")

        assert isinstance(settings.delivery, NoDelivery)
        assert settings.publishes is False
        assert "Library item" in settings.delivery.reason

    def test_it_takes_the_rest_of_the_settings_like_a_book(
        self, tmp_path: Path
    ) -> None:
        folder = tmp_path / "articles"
        folder.mkdir()

        settings = RunSettings.for_directory(
            folder,
            work_dir=tmp_path / "work",
            voice="pf_dora",
            task="podcast",
            mode="process",
            skip_confirmation=True,
        )

        assert settings.source == folder
        assert settings.narration.voice == "pf_dora"
        assert settings.scripting.task == "podcast"
        assert settings.mode == "process"
        assert settings.checks.confirm is False
