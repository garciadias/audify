# REST API

Audify exposes a FastAPI HTTP server for programmatic access.

## Starting the API

```bash
# Development mode (auto-reload)
task api
# which runs: uv run uvicorn audify.api.app:app --reload --host 0.0.0.0 --port 8000

# Via Docker (starts with Kokoro and Ollama)
docker compose --profile kokoro --profile ollama --profile api up -d
```

The API runs on `http://localhost:8000` by default.

Interactive Swagger docs: `http://localhost:8000/docs`

## Logs

The server keeps a rotating log file of its own (10 MB, 3 older files) at
`AUDIFY_API_LOG_FILE`, because it has no work folder to move a log into the way
a command line run has. The compose service sets it to `/app/logs/audify.log`
and mounts the directory on the `api_logs` volume, so the log outlives the
container:

```bash
docker compose exec api tail -f /app/logs/audify.log
```

## Endpoints

| Method | Path           | Description                      |
|--------|----------------|----------------------------------|
| GET    | `/health`      | Health check                     |
| GET    | `/metrics`     | Prometheus metrics (request counts, latencies, requests in flight) |
| GET    | `/providers`   | List available TTS providers     |
| GET    | `/voices`      | List voices (query: `provider`, `language`) |
| POST   | `/synthesize`  | Convert an EPUB to M4B, a PDF to MP3 |
| POST   | `/audiobook`   | Convert EPUB/PDF to M4B audiobook|

Both paths tag what they write with the book's own metadata (title, author,
narrator and, for an EPUB, the cover), read from the file itself and from a
`metadata.override.json` in the output folder. A PDF carries no cover of its
own, so a PDF run has one only when metadata enrichment finds it.

## Form fields

Both `POST` endpoints take a multipart form:

| Field | Endpoints | Default | Description |
|-------|-----------|---------|-------------|
| `file` | both | required | The EPUB or PDF |
| `voice` | both | `ef_dora` | Voice ID for the provider |
| `language` | both | the language the file declares, else `AUDIFY_DEFAULT_LANGUAGE` (`en`) | Language the book is written in |
| `tts_provider` | both | `TTS_PROVIDER`, else `kokoro` | `kokoro`, `openai`, `aws`, `google` or `qwen` |
| `translate` | both | none | Language to translate into |
| `llm_model` | `/audiobook` | `OLLAMA_MODEL`, else `magistral:24b` | Script LLM; `api:<provider>/<model>` for a commercial API |
| `llm_base_url` | `/audiobook` | `OLLAMA_API_URL`, else `http://localhost:11434` | Ollama endpoint |
| `max_chapters` | `/audiobook` | all | Narrate at most this many chapters |
| `chapters` | `/audiobook` | all | Chapters to narrate (EPUB only), as the CLI's `--chapters` |
| `graph` | `/audiobook` | `false` | Run the LangGraph pipeline, as the CLI's `--graph` |
| `library_root` | `/audiobook` | none | Publish the finished book there as a Library item |
| `replace_item` | `/audiobook` | `false` | With `library_root`: replace an item made from other chapters |

The default voice is the server's (`ef_dora`), not the command line's
(`af_bella`), so send `voice` with each request.

## Which language a request narrates in

Both `POST` endpoints resolve the narration language in one order, the same
for every file type and every endpoint:

1. the request's own `language` field;
2. the language the file declares about itself: an EPUB's `dc:language`, a
   PDF's `/Lang` (which most documents leave out);
3. the configured default, `AUDIFY_DEFAULT_LANGUAGE`, which is `en` when
   unset.

A regional declaration narrows to its language, so a file declaring `pt-BR`
narrates as `pt`: a voice and a phoneme table are chosen per language, not per
locale. `GET /voices` defaults to the same configured language.

An EPUB whose text is not in the language it declares is what the `language`
field is for; it wins over every declaration.

## Upload limits

An upload is checked before any of it reaches the disk:

| Condition | Answer | On disk |
|-----------|--------|---------|
| The file name does not end in `.epub` or `.pdf` | 400 | nothing is written |
| The body is larger than `AUDIFY_MAX_UPLOAD_BYTES` | 413 | the partial file is removed |

`AUDIFY_MAX_UPLOAD_BYTES` defaults to 512 MiB (`536870912`), comfortably above
the largest real EPUB or PDF book and far below a container filesystem. Set it
higher for a deployment that narrates larger files, lower to bound what one
request may store. A value that is not a positive whole number is refused with
a warning and the default is used.

## Examples

### Synthesize an EPUB to M4B

```bash
curl -X POST http://localhost:8000/synthesize \
  -F "file=@book.epub" \
  -F "voice=af_bella" \
  -F "language=en" \
  --output book.m4b
```

### Create an M4B audiobook

```bash
curl -X POST http://localhost:8000/audiobook \
  -F "file=@book.epub" \
  -F "voice=af_bella" \
  -F "language=en" \
  --output book.m4b
```

Narrate only some chapters of an EPUB with `chapters` (same syntax as the
CLI's `--chapters`). A malformed value, a number above 10000, or `chapters`
sent with a PDF is a 400:

```bash
curl -X POST http://localhost:8000/audiobook \
  -F "file=@book.epub" \
  -F "chapters=7-20" \
  --output book.m4b
```

### Publishing an upload into a library

An upload publishes a Library item only when the request says where. The
service never reads its own `AUDIFY_LIBRARY_ROOT`, so a caller who cannot see
the server's environment cannot write into its library by accident:

```bash
curl -X POST http://localhost:8000/audiobook \
  -F "file=@book.epub" \
  -F "library_root=/srv/audiobooks" \
  -F "replace_item=true" \
  --output book.m4b
```

Without `library_root` the finished M4B comes back in the response only. The
root must be a different folder from the request's work directory, and a root
that overlaps it is a 400.

:::{note}
A deployment that used to publish through the server's `AUDIFY_LIBRARY_ROOT`
must now send `library_root` with each request; the variable is a command line
default only.
:::

### List available providers

```bash
curl http://localhost:8000/providers
```

### List voices for a provider

```bash
curl "http://localhost:8000/voices?provider=kokoro&language=en"
```
