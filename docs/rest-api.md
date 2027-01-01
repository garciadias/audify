# REST API

Audify exposes a FastAPI HTTP server for programmatic access.

## Starting the API

```bash
# Development mode (auto-reload)
audify api
# or: task api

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
| GET    | `/providers`   | List available TTS providers     |
| GET    | `/voices`      | List voices (query: `provider`, `language`) |
| POST   | `/synthesize`  | Convert an EPUB to M4B, a PDF to MP3 |
| POST   | `/audiobook`   | Convert EPUB/PDF to M4B audiobook|

Both paths tag what they write with the book's own metadata (title, author,
narrator and, for an EPUB, the cover), read from the file itself and from a
`metadata.override.json` in the output folder. A PDF carries no cover of its
own, so a PDF run has one only when metadata enrichment finds it.

## Examples

### Synthesize an EPUB to MP3

```bash
curl -X POST http://localhost:8000/synthesize \
  -F "file=@book.epub" \
  -F "voice=af_bella" \
  -F "language=en" \
  --output book.mp3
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
