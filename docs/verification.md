# Audiobook verification

Audify checks generated audio against what it was asked to narrate, so a
truncated chapter or a missing episode is reported instead of shipped silently.
There are three entry points: a check after each episode is synthesized, a
check on the finished audiobook, and the standalone `audify compare` command.

The first two run inside an EPUB conversion with the default pipeline only:

- PDF sources produce a single episode and skip both checks; run
  `audify compare` on the finished file instead.
- The experimental `--graph` pipeline skips both checks too. It replaces them
  with its own Quality Checks (fidelity and coverage), as described in
  [ADR 0002](adr/0002-langgraph-as-cyclic-graph-substrate.md).

## During synthesis: per-episode duration

After each episode is synthesized, its duration is compared with an estimate
from the script's word count (75 words per minute, minimum 30 seconds). An
episode below 70% of the estimate is logged as a warning.

- By default the run continues after the warning.
- `--warn-stop` (`-ws`) prompts `(y/N)` before continuing.
- `--confirm` (`-y`) never prompts, for unattended runs.

Implementation: `check_chapter_during_synthesis()` in
`audify/verification_integration.py`.

## After the M4B is built: full-audiobook check

When the source file is known, the finished audiobook is compared with it:

- chapters present in the source but missing from the audiobook,
- chapters in the audiobook that the source does not have,
- chapters out of order,
- total duration against an estimate from the source word count. Below 60% is
  reported.

The same `--warn-stop` and `--confirm` rules apply. The audiobook is always
kept, whatever the result.

Implementation: `verify_complete_audiobook()` in
`audify/verification_integration.py`, built on `AudiobookVerifier` in
`audify/verify.py`.

## `audify compare`

Compare any audiobook with its source, outside a synthesis run:

```bash
audify compare book.epub audiobook.m4b
audify compare book.epub audiobook.mp3 --json
audify compare book.pdf audiobook.m4b
```

Chapters are read from:

| Format | Source of chapters |
|--------|--------------------|
| EPUB | spine order, through `EpubReader` |
| PDF | the whole document as one chapter |
| M4B | embedded chapters (via ffprobe), then a `chapters.txt` beside the file |
| MP3 | ID3v2 chapter frames, then FFMETADATA1 |

The report rates the duration ratio (actual / expected):

| Ratio | Reading |
|-------|---------|
| below 0.5 | much shorter: chapters are likely missing |
| 0.5 to 0.9 | shorter: chapters may be abbreviated |
| 0.9 to 1.1 | matches the expected duration |
| 1.1 to 1.5 | slightly longer |
| above 1.5 | much longer |

An LLM-scripted audiobook summarizes its source, so a ratio well below 1 is
normal for it. The ratio is most telling for the `direct` task, which reads
the text as written.

When the file sits inside a Library item, the item manifest (`.audify.json`)
is read as well. An item whose run never produced some Episodes records their
numbers, and the report names them, in the printed summary and under
`summary.item_missing_episodes` in the JSON. That tells a book that was
published incomplete apart from one that is merely shorter than expected.

## Auditing a whole library

Two scripts in `scripts/` run the comparison in bulk:

```bash
# Verify every audiobook under data/output and write one JSON report
uv run python scripts/analyze_audiobooks.py --output-dir data/output \
    --report audiobook_analysis_report.json

# Compare two such reports, e.g. before and after a processing change
uv run python scripts/compare_versions.py baseline.json improved.json \
    --output comparison.json
```
