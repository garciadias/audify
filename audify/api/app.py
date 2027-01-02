"""
Audify REST API

Exposes the core Audify functionality (TTS synthesis and LLM-powered audiobook
creation) as a Docker-deployable FastAPI service.

Endpoints
---------
GET  /health            – liveness probe
GET  /metrics           – Prometheus metrics (request counts and latencies)
GET  /voices            – list voices available from the configured TTS provider
GET  /providers         – list all supported TTS providers
POST /synthesize        – convert an uploaded EPUB to an M4B, a PDF to an MP3
POST /audiobook         – convert an uploaded EPUB/PDF to an M4B audiobook via LLM
"""

import importlib.metadata
import os
import shutil
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.background import BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

from audify.api.language import resolve_request_language
from audify.api.uploads import store_upload
from audify.run_settings import RunSettings
from audify.utils.api_config import get_tts_config
from audify.utils.chapter_selection import parse_chapter_selection
from audify.utils.constants import (
    AVAILABLE_TTS_PROVIDERS,
    DEFAULT_SPEAKER,
    api_log_file_default,
    language_default,
    ollama_api_base_url_default,
    ollama_model_default,
    tts_provider_default,
)
from audify.utils.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

try:
    _version = importlib.metadata.version("audify-cli")
except importlib.metadata.PackageNotFoundError:
    _version = "0.1.0"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Configure logging for the server process before it serves requests.

    The server is an entry point of its own: importing the package no longer
    installs handlers, so without this the API would log nothing below a
    warning. It names its log file (AUDIFY_API_LOG_FILE), because it has no
    work folder to move one into the way a command line run has.
    """
    configure_logging(log_file=api_log_file_default())
    logger.info("Audify API starting (version %s)", _version)
    yield


app = FastAPI(
    title="Audify API",
    description=(
        "Convert ebooks (EPUB, PDF, TXT) into audiobooks using Kokoro TTS "
        "and LLM-powered script generation."
    ),
    version=_version,
    lifespan=lifespan,
)

# Request count, latency and in-flight metrics for Prometheus. Counters live in
# process memory, so the container runs a single uvicorn worker.
Instrumentator(excluded_handlers=["/health", "/metrics"]).instrument(app).expose(
    app, include_in_schema=False
)

# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@app.get("/health", tags=["system"])
def health() -> JSONResponse:
    """Liveness probe — always returns 200 when the server is up."""
    return JSONResponse({"status": "ok"})


# ---------------------------------------------------------------------------
# Metadata endpoints
# ---------------------------------------------------------------------------


@app.get("/providers", tags=["metadata"])
def list_providers() -> JSONResponse:
    """Return all supported TTS provider names."""
    return JSONResponse({"providers": AVAILABLE_TTS_PROVIDERS})


@app.get("/voices", tags=["metadata"])
def list_voices(
    provider: str = tts_provider_default(),
    language: str = language_default(),
) -> JSONResponse:
    """Return available voices for *provider*.

    Query parameters
    ----------------
    provider : str
        One of the values returned by ``GET /providers`` (default: the value of
        the ``TTS_PROVIDER`` environment variable, which defaults to ``kokoro``).
    language : str
        BCP-47 language code such as ``en``, ``es``, ``fr`` (default: the
        value of ``AUDIFY_DEFAULT_LANGUAGE``, which defaults to ``en``).
    """
    try:
        tts_config = get_tts_config(provider=provider, language=language)
        voices = tts_config.get_available_voices()
        return JSONResponse(
            {"provider": provider, "language": language, "voices": voices}
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Error listing voices for provider '{provider}': {exc}")
        raise HTTPException(
            status_code=500, detail="Failed to retrieve voices"
        ) from exc


# ---------------------------------------------------------------------------
# /synthesize  –  simple TTS (no LLM)
# ---------------------------------------------------------------------------


@app.post("/synthesize", tags=["synthesis"])
def synthesize(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="EPUB or PDF file to synthesize"),
    voice: str = Form(DEFAULT_SPEAKER, description="Voice ID"),
    language: Optional[str] = Form(
        None,
        description=(
            "Language the book is written in (e.g. 'en'); when absent, the "
            "language the file declares, else AUDIFY_DEFAULT_LANGUAGE"
        ),
    ),
    tts_provider: str = Form(
        tts_provider_default(), description="TTS provider name"
    ),
    translate: Optional[str] = Form(
        None, description="Translate to this language before synthesis"
    ),
) -> FileResponse:
    """Convert an uploaded EPUB or PDF file to one audio file, without an LLM.

    The response is a binary download: an M4B with chapters for an EPUB, a
    single MP3 for a PDF. Either carries the book's own tags (title, author,
    Narrator), resolved from the file and a Metadata override beside it.

    The narration language is resolved in one order, the same for every file
    type and for ``POST /audiobook``: the ``language`` field, then the
    language the file declares (an EPUB's ``dc:language``, a PDF's ``/Lang``),
    then the configured default (``AUDIFY_DEFAULT_LANGUAGE``, ``en`` when
    unset).

    An upload whose name does not end in ``.epub`` or ``.pdf`` is refused with
    400 before any of it is stored, and one larger than
    ``AUDIFY_MAX_UPLOAD_BYTES`` (512 MiB by default) with 413.
    """
    with tempfile.TemporaryDirectory(prefix="audify_api_synth_") as tmp:
        tmp_path = Path(tmp)
        input_path = store_upload(file, tmp_path)
        resolved_language = resolve_request_language(language, input_path)

        output_dir = tmp_path / "output"
        output_dir.mkdir()

        try:
            from audify.text_to_speech import (
                BaseSynthesizer,
                EpubSynthesizer,
                PdfSynthesizer,
            )

            synth: BaseSynthesizer
            ext = input_path.suffix.lower()
            if ext == ".epub":
                synth = EpubSynthesizer(
                    path=input_path,
                    language=resolved_language,
                    speaker=voice,
                    translate=translate,
                    output_dir=output_dir,
                    tts_provider=tts_provider,
                )
            else:
                synth = PdfSynthesizer(
                    pdf_path=input_path,
                    language=resolved_language,
                    speaker=voice,
                    translate=translate,
                    output_dir=output_dir,
                    tts_provider=tts_provider,
                )

            result_path = synth.synthesize()

            if not result_path.exists():
                raise HTTPException(
                    status_code=500, detail="Synthesis produced no output file"
                )

            # Copy result out before temp directory is cleaned up
            permanent_tmp = tempfile.NamedTemporaryFile(
                suffix=result_path.suffix, delete=False
            )
            shutil.copy(result_path, permanent_tmp.name)
            permanent_tmp.close()
            background_tasks.add_task(os.remove, permanent_tmp.name)

            return FileResponse(
                path=permanent_tmp.name,
                media_type="audio/mpeg",
                filename=result_path.name,
                background=background_tasks,
            )

        except HTTPException:
            raise
        except ValueError as exc:
            logger.warning(f"Invalid synthesis request: {exc}")
            raise HTTPException(
                status_code=400, detail="Invalid request parameters"
            ) from exc
        except Exception as exc:
            logger.error(f"Synthesis failed: {exc}", exc_info=True)
            raise HTTPException(status_code=500, detail="Synthesis failed") from exc


# ---------------------------------------------------------------------------
# /audiobook  –  LLM-powered M4B creation
# ---------------------------------------------------------------------------


@app.post("/audiobook", tags=["synthesis"])
def create_audiobook(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="EPUB or PDF file"),
    voice: str = Form(DEFAULT_SPEAKER, description="Voice ID"),
    language: Optional[str] = Form(
        None,
        description=(
            "Language the book is written in (e.g. 'en'); when absent, the "
            "language the file declares, else AUDIFY_DEFAULT_LANGUAGE"
        ),
    ),
    tts_provider: str = Form(
        tts_provider_default(), description="TTS provider name"
    ),
    llm_model: str = Form(
        ollama_model_default(), description="LLM model for script generation"
    ),
    llm_base_url: str = Form(
        ollama_api_base_url_default(), description="Ollama base URL"
    ),
    translate: Optional[str] = Form(None, description="Translate to this language"),
    max_chapters: Optional[int] = Form(
        None, description="Limit number of chapters (useful for testing)"
    ),
    chapters: Optional[str] = Form(
        None,
        description=(
            "Chapters to narrate (EPUB only), numbered as in the reader's "
            "table of contents: e.g. '7-20' or '3,5,9-11'"
        ),
    ),
    graph: bool = Form(
        False,
        description=(
            "Run the LangGraph pipeline instead of the legacy orchestrator "
            "(same as the CLI's --graph; experimental)"
        ),
    ),
    library_root: Optional[str] = Form(
        None,
        description=(
            "Folder the audiobook server scans. Empty (the default) publishes "
            "nothing and the M4B comes back in the response only; the "
            "server's own AUDIFY_LIBRARY_ROOT is never used. Must be separate "
            "from the request's work directory."
        ),
    ),
    replace_item: bool = Form(
        False,
        description=(
            "With library_root: replace the book's Library item even when it "
            "was made from other chapters"
        ),
    ),
) -> FileResponse:
    """Convert an uploaded EPUB or PDF to an M4B audiobook using LLM script generation.

    The response is the M4B audiobook file as a binary download. The upload
    publishes a Library item only when it names a `library_root`.

    The narration language is resolved in one order, the same for every file
    type and for ``POST /synthesize``: the ``language`` field, then the
    language the file declares (an EPUB's ``dc:language``, a PDF's ``/Lang``),
    then the configured default (``AUDIFY_DEFAULT_LANGUAGE``, ``en`` when
    unset).

    An upload whose name does not end in ``.epub`` or ``.pdf`` is refused with
    400 before any of it is stored, and one larger than
    ``AUDIFY_MAX_UPLOAD_BYTES`` (512 MiB by default) with 413.
    """
    try:
        chapter_selection = parse_chapter_selection(chapters)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    upload_suffix = Path(file.filename or "").suffix.lower()
    if chapter_selection and upload_suffix != ".epub":
        # The CLI warns and ignores --chapters for a PDF; an API caller gets
        # no log, so refuse rather than silently narrate the whole document.
        raise HTTPException(
            status_code=400,
            detail="chapters applies to EPUB uploads only; a PDF is one chapter",
        )

    with tempfile.TemporaryDirectory(prefix="audify_api_audiobook_") as tmp:
        tmp_path = Path(tmp)
        input_path = store_upload(file, tmp_path)
        resolved_language = resolve_request_language(language, input_path)

        output_dir = tmp_path / "output"
        output_dir.mkdir()

        try:
            from audify.convert import get_creator

            is_epub = input_path.suffix.lower() == ".epub"
            settings = RunSettings.for_upload(
                input_path,
                work_dir=output_dir,
                language=resolved_language,
                voice=voice,
                tts_provider=tts_provider,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
                translate=translate,
                # Both count chapters, so both need an EPUB; a PDF upload is
                # one chapter and the form's chapter fields do not apply.
                chapter_selection=chapter_selection if is_epub else None,
                max_chapters=max_chapters if is_epub else None,
                use_graph=graph,
                # Stated by the request or not at all: the service's own
                # configuration never decides that an upload may write into
                # the library.
                library_root=library_root or None,
                replace_item=replace_item,
            )
            creator = get_creator(input_path.suffix.lower(), settings)

            if graph:
                from audify.qa.graph import run_graph

                try:
                    creator.progress.start()
                    result_path = run_graph(creator)
                finally:
                    creator.progress.stop()
            else:
                result_path = creator.synthesize()

            # Find the M4B inside the result directory
            m4b_files = list(result_path.glob("*.m4b"))
            if not m4b_files:
                raise HTTPException(
                    status_code=500,
                    detail="Audiobook creation produced no M4B file",
                )
            m4b_path = m4b_files[0]

            permanent_tmp = tempfile.NamedTemporaryFile(suffix=".m4b", delete=False)
            shutil.copy(m4b_path, permanent_tmp.name)
            permanent_tmp.close()
            background_tasks.add_task(os.remove, permanent_tmp.name)

            return FileResponse(
                path=permanent_tmp.name,
                media_type="audio/mp4",
                filename=m4b_path.name,
                background=background_tasks,
            )

        except HTTPException:
            raise
        except ValueError as exc:
            logger.warning(f"Invalid audiobook request: {exc}")
            raise HTTPException(
                status_code=400, detail="Invalid request parameters"
            ) from exc
        except Exception as exc:
            logger.error(f"Audiobook creation failed: {exc}", exc_info=True)
            raise HTTPException(
                status_code=500, detail="Audiobook creation failed"
            ) from exc
