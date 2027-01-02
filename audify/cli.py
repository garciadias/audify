#!/usr/bin/env python3
"""
Audify CLI - Convert ebooks and PDFs to audiobooks using AI text-to-speech.

Unified CLI entry point supporting:
- Direct TTS conversion (--task direct)
- LLM-powered audiobook generation (--task audiobook, podcast, etc.)
- Directory processing
- Multiple TTS providers
"""

import importlib.metadata
import logging
import os
import warnings
from pathlib import Path
from typing import NoReturn, Optional

import click
import requests

import audify.convert as convert_module
from audify.audiobook_creator import DirectoryAudiobookCreator
from audify.prompts.manager import PromptManager
from audify.prompts.tasks import TaskRegistry
from audify.run_settings import RunSettings
from audify.runtime import container_paths
from audify.text_to_speech import VoiceSamplesSynthesizer
from audify.utils.api_config import get_tts_config
from audify.utils.chapter_selection import (
    format_chapter_selection,
    parse_chapter_selection,
)
from audify.utils.constants import (
    AVAILABLE_LANGUAGES,
    AVAILABLE_TTS_PROVIDERS,
    DEFAULT_LANGUAGE_LIST,
    ollama_api_base_url_default,
    ollama_model_default,
    tts_api_base_url_default,
    tts_model_default,
    tts_provider_default,
)
from audify.utils.logging_utils import (
    configure_logging,
    relocate_log_file,
    temporary_log_file,
)
from audify.utils.text import get_file_extension


def _parse_chapters_option(
    ctx: click.Context, param: click.Parameter, value: Optional[str]
) -> Optional[list[int]]:
    """Click callback: turn a --chapters spec into 1-based chapter numbers."""
    try:
        return parse_chapter_selection(value)
    except ValueError as e:
        raise click.BadParameter(str(e), ctx=ctx, param=param) from e


class SubcommandAwareGroup(click.Group):
    """Custom Group that handles subcommand names consumed as the PATH argument.

    With invoke_without_command=True and an optional PATH argument, Click
    parses e.g. "list-tasks" as the PATH value instead of recognising it
    as a subcommand.  This override detects the situation and re-routes.
    """

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        # With interspersed options the group would claim the subcommand's
        # options (--help, --output, ...) or reject the ones it lacks.
        if args and args[0] in self.commands:
            ctx.allow_interspersed_args = False
        return super().parse_args(ctx, args)

    def invoke(self, ctx: click.Context) -> None:
        path_value = ctx.params.get("path")
        if path_value and path_value in self.commands:
            cmd = self.commands[path_value]
            cmd_ctx = cmd.make_context(
                path_value, list(ctx.protected_args + ctx.args), parent=ctx
            )
            ctx.params["path"] = None
            ctx.invoked_subcommand = path_value
            with cmd_ctx:
                cmd.invoke(cmd_ctx)
            return
        super().invoke(ctx)


# Suppress verbose output from external libraries
warnings.filterwarnings("ignore", category=UserWarning)
# The level of the libraries audify calls is a setting of its own
# (AUDIFY_THIRD_PARTY_LOG_LEVEL), applied by configure_logging; pinning them
# here would have importing the CLI change how the importing process logs.

# Ignore UserWarning from pkg_resources about package metadata
warnings.filterwarnings("ignore", category=UserWarning, module="pkg_resources")

try:
    __version__ = importlib.metadata.version("audify-cli")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.1.0"


def _report_stray_log() -> None:
    """Say where the log is when a run ended before it had a work folder.

    A run writes to a temporary directory until its work folder exists and
    the log moves in there; a run that never gets that far (a rejected
    option, a listing, a failure while the creator is built) would otherwise
    leave its records in a directory nobody can guess. A log with no records
    in it is not worth a line.
    """
    stray = temporary_log_file()
    if stray is not None and stray.exists() and stray.stat().st_size:
        click.echo(f"Log file: {stray}", err=True)


def _report_settings(
    lines: list[str],
    logger: logging.Logger,
    terminal_width: int,
    header: str | None = None,
) -> None:
    """Print the settings of a run and mirror them to the log.

    The echoing pass and the logging pass stay separate passes so that a
    verbose run, where the log reaches stdout as well, still prints the
    whole settings block before its mirrored copy.
    """
    click.echo("=" * terminal_width)
    if header:
        click.echo(header.center(terminal_width))
        click.echo("=" * terminal_width)
    for line in lines:
        click.echo(line)
    click.echo("=" * terminal_width)

    if header:
        logger.info(header)
    for line in lines:
        logger.info(line)


class _NoAudioArtifactsError(click.ClickException):
    """A run that should have produced a finished audiobook did not.

    A ``click.ClickException`` so Click still prints ``Error: ...`` on
    stderr and leaves with status 1, and a type of its own so the arm
    that absorbs creator failures can let this one through by name
    instead of letting out every Click exception the creator may raise.
    """


def _finish_run(
    output_path: Path,
    mode: str,
    logger: logging.Logger,
    terminal_width: int,
    completion_message: str,
) -> None:
    """Sync, check and announce the artefacts a finished run produced.

    Raises ``_NoAudioArtifactsError`` when a run that should have produced
    a finished audiobook produced no audio at all, or episode audio with no
    M4B assembled from it; Click prints its message to stderr and leaves
    with status 1. Only ``--process-only`` is exempt: it stops before
    synthesis on purpose, and says so.
    """
    output_path = container_paths.sync_output(output_path, logger=logger)

    # Find the M4B file in the output directory
    m4b_files = list(output_path.glob("*.m4b"))
    m4b_path = m4b_files[0] if m4b_files else None

    if mode != "process" and output_path.exists():
        _require_finished_audiobook(output_path, m4b_path, logger)

    click.echo("\n" + "=" * terminal_width)
    click.echo("✓ Audiobook creation complete!".center(terminal_width))
    click.echo("=" * terminal_width)
    if m4b_path:
        click.echo(f"M4B file: {m4b_path}")
    click.echo(f"Output directory: {output_path}")
    click.echo("=" * terminal_width)

    logger.info("\n" + "=" * terminal_width)
    logger.info(completion_message)
    logger.info(f"Output directory: {output_path}")
    if m4b_path:
        logger.info(f"M4B file: {m4b_path}")
    logger.info("=" * terminal_width)


def _require_finished_audiobook(
    output_path: Path, m4b_path: Optional[Path], logger: logging.Logger
) -> None:
    """Refuse a run that synthesised audio but finished no audiobook.

    A full run and a ``--synthesize-only`` run both assemble the M4B, so
    the episode files alone are not proof that the run succeeded: that is
    how a PDF run that never assembled anything reported success.
    """
    if not _contains_audio_artifacts(output_path):
        message = (
            "No audio artifacts were generated in the output "
            "directory. Check TTS/LLM logs for errors and verify "
            "provider settings."
        )
    elif m4b_path is None:
        message = (
            "No M4B file was assembled in the output directory, so the run "
            "produced episode audio but no finished audiobook. Check the log "
            "for assembly errors."
        )
    else:
        return

    logger.error(message)
    raise _NoAudioArtifactsError(f"{message}\nOutput directory: {output_path}")


def _handle_run_failure(
    ctx: click.Context,
    error: BaseException,
    logger: logging.Logger,
    llm_model: str,
    cancelled_message: str,
) -> NoReturn:
    """Log a cancelled or failed run and leave with status 1.

    Nothing is echoed: both arms report through the log only, as they
    always have.
    """
    if isinstance(error, KeyboardInterrupt):
        logger.info(cancelled_message)
    else:
        logger.error(f"Error: {error}")
        logger.error("Please check your configuration and try again.")
        if "Could not connect to LLM" in str(error):
            logger.error("Tip: Make sure Ollama is running: ollama serve")
            logger.error(f"  ollama pull {llm_model}")
    ctx.exit(1)


def _contains_audio_artifacts(output_path: Path) -> bool:
    """Return True when output path contains generated audio artifacts."""
    if not output_path.exists():
        return False

    if output_path.is_file():
        return output_path.suffix.lower() in {".mp3", ".wav", ".m4b"}

    for pattern in ("*.mp3", "*.wav", "*.m4b"):
        if any(output_path.rglob(pattern)):
            return True

    return False


@click.group(
    cls=SubcommandAwareGroup,
    invoke_without_command=True,
    context_settings={
        "allow_extra_args": True,
        "allow_interspersed_args": True,
    },
)
@click.option(
    "--language",
    "-l",
    type=click.Choice(DEFAULT_LANGUAGE_LIST, case_sensitive=False),
    default="en",
    help="Language the book is written in. The audio is in this language, "
    "or in the --translate language when translating.",
)
@click.option(
    "--voice-model",
    "-vm",
    type=str,
    default=tts_model_default(),
    help="Model name sent to the Kokoro-compatible speech API "
    f"(default: TTS_MODEL or '{tts_model_default()}'). "
    "Use 'phonon' for Ollama's Phonon TTS.",
)
@click.option(
    "--translate",
    "-t",
    type=click.Choice(DEFAULT_LANGUAGE_LIST, case_sensitive=False),
    help="Translate the text to the specified language.",
    default=None,
)
@click.option(
    "--voice",
    "-v",
    type=str,
    default="af_bella",
    help="Path to the speaker's voice or voice name if using Kokoro API.",
)
@click.option(
    "--save-text",
    "-st",
    is_flag=True,
    help="Save the extracted text to a file.",
)
@click.option(
    "--llm-base-url",
    type=str,
    default=ollama_api_base_url_default(),
    help=f"Base URL for the LLM API (default: {ollama_api_base_url_default()}).",
)
@click.option(
    "--llm-model",
    "-m",
    "-lm",
    type=str,
    default=None,
    help=f"The LLM model to use. For Ollama: model name "
    f"(default: {ollama_model_default()}). For commercial APIs: "
    f"'api:<provider>/<model>', a LiteLLM model name (e.g., "
    f"'api:deepseek/deepseek-chat'). "
    f"Requires API keys in .keys file or environment variables.",
)
@click.option(
    "--max-chapters",
    "-mc",
    type=int,
    help="Maximum number of chapters/episodes to create (only for EPUB).",
    default=None,
)
@click.option(
    "--chapters",
    "-ch",
    "chapter_selection",
    type=str,
    default=None,
    callback=_parse_chapters_option,
    help="Chapters to narrate (only for EPUB), numbered as in the table of "
    "contents audify prints: e.g. '7-20' or '3,5,9-11'. Applied before "
    "--max-chapters. The run writes to its own <book>_chapters_<selection> "
    "folder.",
)
@click.option(
    "--confirm",
    "-y",
    is_flag=True,
    default=False,
    help="Skip confirmation before proceeding.",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default=None,
    help="Output directory or file path for the result.",
)
@click.option(
    "--library-root",
    type=click.Path(file_okay=False),
    default=None,
    envvar="AUDIFY_LIBRARY_ROOT",
    help="Folder the audiobook server scans. When set, a finished book is "
    "published there as a Library item (Author/Title/ with the M4B, the source "
    "ebook, cover.jpg and metadata.json). Must be separate from --output.",
)
@click.option(
    "--replace-item",
    is_flag=True,
    default=False,
    help="With --library-root: replace the book's Library item even when it "
    "was made from other chapters (a full book and a --chapters run). Without "
    "it, such a run is not published and its M4B stays in the work folder.",
)
@click.option(
    "--enrich/--no-enrich",
    "enrich",
    default=None,
    help="Fill the book's empty metadata fields from the public catalogues "
    "and from the run's LLM. Default: on when the run publishes to "
    "--library-root, off otherwise. AUDIFY_METADATA_LOOKUP=0 turns both "
    "lookups off whatever this says.",
)
@click.option(
    "--tts-provider",
    "-tp",
    type=click.Choice(AVAILABLE_TTS_PROVIDERS, case_sensitive=False),
    default=tts_provider_default(),
    help=f"TTS provider to use (default: {tts_provider_default()}). "
    "Options: kokoro (local), openai, aws (Polly), google (Cloud TTS).",
)
@click.option(
    "--task",
    "-T",
    type=str,
    default="audiobook",
    help="Task name for prompt selection (e.g., 'audiobook', 'podcast', "
    "'summary', 'meditation', 'lecture', 'direct'). Defaults to 'audiobook'.",
)
@click.option(
    "--prompt-file",
    "-pf",
    type=click.Path(exists=True, file_okay=True, dir_okay=False),
    default=None,
    help="Path to a custom prompt file. Overrides --task prompt.",
)
@click.option(
    "--list-languages",
    "-ll",
    is_flag=True,
    help="List available languages.",
)
@click.option(
    "--list-models",
    "-lmm",
    is_flag=True,
    help="List available TTS models.",
)
@click.option(
    "--list-voices",
    "-lv",
    is_flag=True,
    help="List available TTS voices.",
)
@click.option(
    "--list-tts-providers",
    "-ltp",
    is_flag=True,
    help="List available TTS providers and their configuration requirements.",
)
@click.option(
    "--create-voice-samples",
    "-cvs",
    is_flag=True,
    help="Create a sample M4B audiobook with all available model-voice combinations.",
)
@click.option(
    "--max-samples",
    "-ms",
    type=int,
    default=5,
    help="Maximum number of voice samples to create when using --create-voice-samples.",
)
@click.option(
    "--process-only",
    is_flag=True,
    default=False,
    help="Only extract text and generate scripts (no TTS synthesis). "
    "Use --synthesize-only later to produce audio.",
)
@click.option(
    "--synthesize-only",
    is_flag=True,
    default=False,
    help="Skip text extraction and script generation; synthesise "
    "audio from previously saved scripts (requires a prior "
    "--process-only run).",
)
@click.option(
    "--graph",
    is_flag=True,
    default=False,
    help=(
        "Run the LangGraph-based agentic pipeline instead of the legacy "
        "orchestrator (experimental). Honours --process-only/--synthesize-only. "
        "The skeleton skips the per-chapter duration check and the post-M4B "
        "verify_complete_audiobook check — both map to Quality Checks that the "
        "cyclic-detector PRs replace (see docs/adr/0002 and CONTEXT.md)."
    ),
)
@click.option(
    "--fidelity-check",
    is_flag=True,
    default=False,
    help=(
        "Enable the cycle-3 boundary-sampling fidelity check (requires --graph "
        "and the docker-compose STT service). Transcribes the head/tail of each "
        "episode and re-chunks/re-synthesizes chapters that look truncated, up "
        "to 3 attempts. Self-disables when no STT service is reachable."
    ),
)
@click.option(
    "--verbose",
    is_flag=True,
    help="Show detailed log messages in terminal.",
)
@click.option(
    "--warn-stop",
    "-ws",
    is_flag=True,
    default=False,
    help="Prompt user when verification detects short chapters or issues."
    " (Default: only log warnings, always continue.)",
)
@click.argument("path", required=False, type=click.Path())
@click.version_option(__version__, "--version", "-V", message="audify %(version)s")
@click.pass_context
def cli(
    ctx: click.Context,
    language: str,
    voice_model: str,
    translate: str | None,
    voice: str,
    save_text: bool,
    llm_base_url: str,
    llm_model: str,
    max_chapters: int | None,
    chapter_selection: list[int] | None,
    confirm: bool,
    output: str | None,
    library_root: str | None,
    replace_item: bool,
    enrich: bool | None,
    tts_provider: str,
    task: str,
    prompt_file: str | None,
    list_languages: bool,
    list_models: bool,
    list_voices: bool,
    list_tts_providers: bool,
    create_voice_samples: bool,
    max_samples: int,
    process_only: bool,
    synthesize_only: bool,
    graph: bool,
    fidelity_check: bool,
    verbose: bool,
    warn_stop: bool,
    path: str | None,
):
    """Audify: Convert ebooks and PDFs to audiobooks using AI text-to-speech."""
    if ctx.invoked_subcommand is not None:
        return

    path_str = path

    configure_logging(verbose=verbose)
    ctx.call_on_close(_report_stray_log)
    logger = logging.getLogger(__name__)

    try:
        terminal_width = os.get_terminal_size()[0]
    except OSError:
        terminal_width = 80

    if list_tts_providers:
        click.echo("=" * terminal_width)
        click.echo("Available TTS Providers".center(terminal_width))
        click.echo("=" * terminal_width)
        click.echo("\nProvider\tStatus\t\tConfiguration")
        click.echo("-" * terminal_width)

        provider_info = {
            "kokoro": {
                "name": "Kokoro (Local)",
                "config": "TTS_API_URL (default: http://localhost:8887/v1), "
                "TTS_MODEL (default: kokoro)",
            },
            "openai": {
                "name": "OpenAI TTS",
                "config": "OPENAI_API_KEY, OPENAI_TTS_MODEL, OPENAI_TTS_VOICE",
            },
            "aws": {
                "name": "AWS Polly",
                "config": "AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, "
                "AWS_REGION, AWS_POLLY_VOICE",
            },
            "google": {
                "name": "Google Cloud TTS",
                "config": "GOOGLE_APPLICATION_CREDENTIALS, GOOGLE_TTS_VOICE",
            },
        }

        for provider in AVAILABLE_TTS_PROVIDERS:
            try:
                config = get_tts_config(provider=provider, language=language)
                status = "Available" if config.is_available() else "Not configured"
            except Exception:
                status = "Not available"

            info = provider_info.get(provider, {"name": provider, "config": "N/A"})
            click.echo(f"{info['name']:<16}\t{status:<16}\t{info['config']}")

        click.echo("\n" + "=" * terminal_width)
        click.echo(
            "Set TTS_PROVIDER environment variable or use --tts-provider/-tp flag"
        )
        click.echo("=" * terminal_width)
        return

    if create_voice_samples:
        click.echo("=" * terminal_width)
        click.echo("Creating Voice Samples M4B".center(terminal_width))
        click.echo("=" * terminal_width)
        synthesizer = VoiceSamplesSynthesizer(
            language=language,
            translate=translate,
            max_samples=max_samples,
            output_dir=output,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            voice=voice,
        )
        synthesizer.synthesize()
        return

    if list_languages:
        click.echo("=" * terminal_width)
        click.echo("Available languages:".center(terminal_width))
        click.echo("=" * terminal_width)
        click.echo("Language\tCode")
        click.echo("--------\t----")
        for lang, code in AVAILABLE_LANGUAGES.items():
            click.echo(f"{lang:<10}\t{code}")
        click.echo("=" * terminal_width)
        return

    if list_models:
        click.echo("=" * terminal_width)
        click.echo("Available models:".center(terminal_width))
        click.echo("=" * terminal_width)
        try:
            from audify.utils.api_config import _retry_request

            def _fetch_models():
                resp = requests.get(f"{tts_api_base_url_default()}/models", timeout=5)
                resp.raise_for_status()
                return resp.json().get("data", [])

            models = _retry_request(
                _fetch_models,
                api_name=f"Kokoro API ({tts_api_base_url_default()}/models)",
            )
            model_names = sorted(model.get("id") for model in models if "id" in model)
            click.echo("\n".join(model_names))
        except Exception as e:
            click.echo(f"Error fetching models from Kokoro API: {e}")
        return

    if list_voices:
        click.echo("=" * terminal_width)
        click.echo(
            f"Available voices for {tts_provider.upper()}:".center(terminal_width)
        )
        click.echo("=" * terminal_width)
        try:
            config = get_tts_config(provider=tts_provider, language=language)
            voices = config.get_available_voices()
            if voices:
                if tts_provider == "kokoro":
                    voice_groups: dict[str, list[str]] = {}
                    for v in voices:
                        prefix = v.split("_")[0] if "_" in v else "other"
                        if prefix not in voice_groups:
                            voice_groups[prefix] = []
                        voice_groups[prefix].append(v)

                    for prefix in sorted(voice_groups.keys()):
                        click.echo(f"\n{prefix.upper()} voices:")
                        for v in sorted(voice_groups[prefix]):
                            click.echo(f"  {v}")
                else:
                    click.echo(f"\nVoices for {tts_provider}:")
                    for v in sorted(voices):
                        click.echo(f"  {v}")
            else:
                click.echo(f"No voices found for {tts_provider}.")
        except Exception as e:
            click.echo(f"Error fetching voices from {tts_provider}: {e}")
        return

    if path_str is None:
        click.echo(ctx.get_help())
        return

    path_str, output = container_paths.resolve_paths(path_str, output, logger=logger)

    effective_llm_model = llm_model or ollama_model_default()

    # Resolve processing mode from CLI flags
    if process_only and synthesize_only:
        raise click.ClickException(
            "--process-only and --synthesize-only are mutually exclusive."
        )
    if process_only:
        mode = "process"
    elif synthesize_only:
        mode = "synthesize"
    else:
        mode = "full"

    if fidelity_check and not graph:
        raise click.ClickException("--fidelity-check requires --graph.")

    path_obj = Path(path_str)

    if not path_obj.exists():
        raise click.ClickException(f"Path '{path_str}' does not exist.")

    path_obj = container_paths.stage_input(path_obj, logger=logger)
    path_str = str(path_obj)

    settings_lines = [
        f"Language: {language}",
        f"LLM Model: {effective_llm_model}",
        f"TTS Provider: {tts_provider}",
        f"Task: {task}",
        f"Mode: {mode}",
    ]
    if prompt_file:
        settings_lines.append(f"Prompt file: {prompt_file}")
    if translate:
        settings_lines.append(f"Translation: {language} -> {translate}")

    if path_obj.is_dir():
        directory_lines = [f"Source directory: {path_str}", *settings_lines]
        if chapter_selection:
            directory_lines.append(
                "Warning: --chapters applies to a single EPUB and is ignored "
                "in directory mode."
            )
        _report_settings(
            directory_lines,
            logger,
            terminal_width,
            header="Directory Mode: Processing multiple files",
        )

        try:
            dir_settings = RunSettings.for_directory(
                path_str,
                work_dir=output,
                language=language,
                voice=voice,
                voice_model=voice_model,
                translate=translate,
                save_text=save_text,
                llm_base_url=llm_base_url,
                llm_model=effective_llm_model,
                tts_provider=tts_provider,
                task=task,
                prompt_file=prompt_file,
                mode=mode,
                skip_confirmation=confirm,
                warn_stop=warn_stop,
                enrich=enrich,
                # --library-root names where one book is published, and a
                # folder of files is not one book: a directory run publishes
                # nothing, and neither do its per file runs.
            )
            dir_creator = DirectoryAudiobookCreator(settings=dir_settings)
            relocate_log_file(dir_creator.audiobook_path)
            _finish_run(
                Path(dir_creator.synthesize()),
                mode,
                logger,
                terminal_width,
                "Directory audiobook creation complete!",
            )
        except _NoAudioArtifactsError:
            raise
        except (KeyboardInterrupt, Exception) as e:
            _handle_run_failure(
                ctx,
                e,
                logger,
                effective_llm_model,
                "Directory audiobook creation cancelled by user.",
            )

    else:
        file_extension = get_file_extension(path_str)

        file_lines = [f"Source file: {path_str}", *settings_lines]
        if max_chapters:
            file_lines.append(f"Max episodes: {max_chapters}")
        if chapter_selection:
            if file_extension == ".epub":
                file_lines.append(
                    f"Chapters: {format_chapter_selection(chapter_selection)}"
                )
            else:
                file_lines.append(
                    "Warning: --chapters applies to EPUB only; ignored."
                )
        _report_settings(file_lines, logger, terminal_width)

        try:
            run_settings = RunSettings.for_book(
                path_str,
                work_dir=output,
                language=language,
                voice=voice,
                voice_model=voice_model,
                translate=translate,
                save_text=save_text,
                llm_base_url=llm_base_url,
                llm_model=effective_llm_model,
                tts_provider=tts_provider,
                task=task,
                prompt_file=prompt_file,
                mode=mode,
                # Both count chapters, so both apply to an EPUB; the report
                # above says so when the source is not one.
                chapter_selection=(
                    chapter_selection if file_extension == ".epub" else None
                ),
                max_chapters=max_chapters if file_extension == ".epub" else None,
                skip_confirmation=confirm,
                warn_stop=warn_stop,
                use_graph=graph,
                fidelity_check=fidelity_check,
                library_root=library_root,
                replace_item=replace_item,
                enrich=enrich,
            )
            creator = convert_module.get_creator(file_extension, run_settings)
            # The creator names the work folder, so this is the first moment
            # the run has somewhere of its own to keep its log.
            relocate_log_file(creator.audiobook_path)
            if graph:
                from audify.qa.graph import run_graph

                try:
                    creator.progress.start()
                    output_path = run_graph(creator)
                finally:
                    creator.progress.stop()
            else:
                output_path = creator.synthesize()
            _finish_run(
                Path(output_path),
                mode,
                logger,
                terminal_width,
                "Audiobook creation complete!",
            )
        except _NoAudioArtifactsError:
            raise
        except (KeyboardInterrupt, Exception) as e:
            _handle_run_failure(
                ctx,
                e,
                logger,
                effective_llm_model,
                "Audiobook creation cancelled by user.",
            )


@cli.command("list-tasks")
def list_tasks():
    """List all available transformation tasks."""
    try:
        terminal_width = os.get_terminal_size()[0]
    except OSError:
        terminal_width = 80

    tasks = TaskRegistry.get_all()

    click.echo("=" * terminal_width)
    click.echo("Available Tasks".center(terminal_width))
    click.echo("=" * terminal_width)
    click.echo()
    click.echo(f"{'Task':<15} {'Requires LLM':<15} {'Output':<12} Description")
    click.echo("-" * terminal_width)

    descriptions = {
        "direct": "Direct TTS conversion, no LLM processing",
        "audiobook": "Transform text into an engaging audiobook script",
        "podcast": "Transform text into a comprehensive talk/podcast",
        "summary": "Create a concise audio summary",
        "meditation": "Transform text into a guided meditation script",
        "lecture": "Transform text into an engaging classroom lecture",
    }

    for name in sorted(tasks.keys()):
        task = tasks[name]
        llm = "Yes" if task.requires_llm else "No"
        desc = descriptions.get(name, "Custom task")
        click.echo(f"  {name:<13} {llm:<15} {task.output_structure:<12} {desc}")

    click.echo()
    click.echo("=" * terminal_width)
    click.echo("Usage: audify <input> --task <task-name>")
    click.echo("       audify <input> --prompt-file <path>")
    click.echo("=" * terminal_width)


@cli.command("validate-prompt")
@click.argument("prompt_file", type=click.Path(exists=True))
def validate_prompt(prompt_file: str):
    """Validate a custom prompt file."""
    manager = PromptManager()
    prompt = manager.load_prompt_file(prompt_file)
    is_valid, message = manager.validate_prompt(prompt)

    if is_valid:
        click.echo(f"Prompt file is valid: {prompt_file}")
        click.echo(f"  Length: {len(prompt)} characters")
        click.echo(f"  Preview: {prompt[:100]}...")
    else:
        raise click.ClickException(f"Prompt validation failed: {message}")


@cli.command("compare")
@click.argument(
    "source_file",
    type=click.Path(exists=True, file_okay=True, dir_okay=False),
)
@click.argument(
    "audiobook_file",
    type=click.Path(exists=True, file_okay=True, dir_okay=False),
)
@click.option(
    "--json",
    is_flag=True,
    default=False,
    help="Output results as JSON instead of human-readable format.",
)
@click.option(
    "--verbose",
    is_flag=True,
    default=False,
    help="Show detailed comparison output.",
)
def compare(source_file: str, audiobook_file: str, json: bool, verbose: bool):
    """Compare an audiobook against its source EPUB/PDF file.

    Verifies that all chapters from the source file are present in the
    generated audiobook, checks ordering, and estimates content coverage.

    Examples:
        audify compare book.epub audiobook.m4b
        audify compare book.epub audiobook.mp3 --json
    """
    from audify.verify import AudiobookVerifier

    try:
        verifier = AudiobookVerifier(source_file, audiobook_file)

        if json:
            import json as json_module

            report = verifier.generate_report()
            click.echo(json_module.dumps(report, indent=2))
        else:
            verifier.print_report()

    except FileNotFoundError as e:
        raise click.ClickException(str(e))
    except ValueError as e:
        raise click.ClickException(f"Invalid file format: {e}")
    except Exception as e:
        raise click.ClickException(f"Comparison failed: {e}")


@cli.command("publish")
@click.option(
    "--adopt",
    is_flag=True,
    required=True,
    help="Turn outputs made before Library items existed into Library items.",
)
@click.option(
    "--output",
    "-o",
    "output_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default="data/output",
    show_default=True,
    help="Folder holding the old outputs (the work directory).",
)
@click.option(
    "--library-root",
    type=click.Path(file_okay=False, path_type=Path),
    envvar="AUDIFY_LIBRARY_ROOT",
    required=True,
    help="Folder the audiobook server scans. Env: AUDIFY_LIBRARY_ROOT.",
)
@click.option(
    "--ebooks",
    "ebook_dirs",
    type=click.Path(file_okay=False, path_type=Path),
    multiple=True,
    help="Folder to search for the source EPUB/PDF files (repeatable).",
)
@click.option(
    "--narrator",
    default=None,
    help='Narrator label for adopted books, e.g. "Kokoro (af_bella)". Taken '
    "as given, so an older voice no current setting can name is kept; a "
    "label of another shape is reported and adopted anyway.",
)
@click.option(
    "--infer",
    is_flag=True,
    default=False,
    help="Also run LLM inference (rung 2 of metadata enrichment) for each "
    "adopted book, filling an empty description, genres, tags and subtitle "
    "from the book's own text. Off by default, so adopting a folder of old "
    "outputs needs no LLM.",
)
@click.option(
    "--llm-base-url",
    type=str,
    default=ollama_api_base_url_default(),
    help=f"With --infer: base URL for the LLM API "
    f"(default: {ollama_api_base_url_default()}).",
)
@click.option(
    "--llm-model",
    "-m",
    "-lm",
    type=str,
    default=None,
    help=f"With --infer: the LLM model to use "
    f"(default: {ollama_model_default()}). For commercial APIs: "
    f"'api:model_name'.",
)
@click.option(
    "--replace-item",
    is_flag=True,
    default=False,
    help=(
        "Re-publish over a Library item made from other chapters. Careless "
        "use overwrites an item: the adopted output replaces the audio of "
        "the item it matches, and its old M4B is then removed."
    ),
)
@click.option(
    "--apply",
    "apply_changes",
    is_flag=True,
    default=False,
    help="Carry out the plan. Without it, only print what would happen.",
)
def publish(
    adopt: bool,
    output_dir: Path,
    library_root: Path,
    ebook_dirs: tuple[Path, ...],
    narrator: Optional[str],
    infer: bool,
    llm_base_url: str,
    llm_model: Optional[str],
    replace_item: bool,
    apply_changes: bool,
):
    """Publish existing outputs into the Library root without new TTS.

    Pairs each old M4B with its source ebook, writes book tags,
    metadata.json and the item manifest, and moves it into the
    Author/Title layout. Dry run unless --apply is given; the old work
    folders keep their scripts and episodes, only the old M4B goes.
    """
    from audify.audiobook_creator import LLMClient, metadata_generator
    from audify.library.adopt import Adoption
    from audify.library.adopt import adopt as run_adopt
    from audify.library.metadata import looks_like_narrator
    from audify.library.publish import check_separate

    try:
        check_separate(library_root, output_dir)
    except ValueError as e:
        raise click.ClickException(str(e))
    if narrator and not looks_like_narrator(narrator):
        click.echo(
            f'Warning: --narrator "{narrator}" does not read as '
            '"Engine (voice)", the form Audify writes (for example '
            '"Kokoro (af_bella)"). Adopting it as given.'
        )
    generate = None
    if infer:
        model = llm_model or ollama_model_default()
        click.echo(f"Inferring metadata with {model} at {llm_base_url}.")
        generate = metadata_generator(LLMClient(llm_base_url, model))
    run_adopt(
        output_dir,
        library_root,
        list(ebook_dirs),
        apply=apply_changes,
        adoption=Adoption(
            narrators=[narrator] if narrator else (),
            infer=generate,
            replace_item=replace_item,
        ),
        echo=click.echo,
    )


if __name__ == "__main__":
    cli()
