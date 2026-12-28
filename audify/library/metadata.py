"""Book metadata: the single record every metadata carrier is generated from.

Book metadata is built from the Source ebook and written, unchanged, into
every carrier: the tags embedded in the M4B (read by any player) and the
Audiobookshelf ``metadata.json`` sidecar. See CONTEXT.md, "Library delivery".
"""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from ebooklib import epub

from audify.utils.text import get_file_name_title

logger = logging.getLogger(__name__)

_ISBN_RE = re.compile(r"(97[89][\d-]{10,14}|\d[\d-]{8,11}[\dXx])")

# A MARC relator code in parentheses, as Calibre appends it to a creator:
# "Crosby, Alfred W. (frw)" is the foreword writer's sort form. Only known
# codes: "(III)" is a name suffix, not a role.
_RELATOR_CODES = (
    "abr|adp|aft|ann|ant|aui|aus|aut|bkp|cmm|cmp|com|cnd|ctb|cwt|dte|dub|edc|"
    "edt|egr|fmo|frw|ill|ilu|ins|isb|itr|ive|ivr|lyr|mfr|mus|nrt|orm|oth|pbd|"
    "pbl|pfr|pht|prf|prg|pro|prt|red|res|rev|spn|stl|trc|trl|wac|wam|wit|wpr|wst"
)
_RELATOR_RE = re.compile(
    rf"\s*\((?:{_RELATOR_CODES}|eds?\.?|orgs?\.?)\)\s*", re.IGNORECASE
)
_INITIAL_RE = re.compile(r"\w\.")
# A role written into the name: "organização Breno Altman", "edited by ...".
_ROLE_PREFIX_RE = re.compile(
    r"^(?:organiza(?:ção|do|da|dores|doras)(?:\s+(?:de|por))?|orgs?\.|"
    r"coordena(?:ção|do|da)(?:\s+(?:de|por))?|coord\.|"
    r"edited\s+by|editado\s+por|edición\s+de|eds?\.)\s+",
    re.IGNORECASE,
)
# Only "and" and "&": Portuguese "e" also joins compound surnames
# ("Melo e Castro"), so it cannot be told from a list.
_NAME_LIST_RE = re.compile(r"\s+(?:and|&)\s+")
_SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "phd", "ph.d."}
_EDITOR_ROLES = {"edt", "org", "pbd"}

# ISO 639-2 (bibliographic and terminology) codes and English names for the
# languages Audify narrates, mapped to ISO 639-1.
_LANGUAGE_ALIASES = {
    "eng": "en", "english": "en",
    "por": "pt", "portuguese": "pt", "português": "pt", "portugues": "pt",
    "spa": "es", "spanish": "es", "español": "es",
    "fra": "fr", "fre": "fr", "french": "fr", "français": "fr",
    "deu": "de", "ger": "de", "german": "de", "deutsch": "de",
    "ita": "it", "italian": "it",
    "zho": "zh", "chi": "zh", "chinese": "zh",
    "jpn": "ja", "japanese": "ja",
    "kor": "ko", "korean": "ko",
    "rus": "ru", "russian": "ru",
    "nld": "nl", "dut": "nl", "dutch": "nl",
    "pol": "pl", "polish": "pl",
    "tur": "tr", "turkish": "tr",
    "ces": "cs", "cze": "cs", "czech": "cs",
    "hun": "hu", "hungarian": "hu",
    "ara": "ar", "arabic": "ar",
    "hin": "hi", "hindi": "hi",
    "cat": "ca", "catalan": "ca",
    "swe": "sv", "swedish": "sv",
}

_LANGUAGE_NAMES = {
    "en": "English", "pt": "Portuguese", "es": "Spanish", "fr": "French",
    "de": "German", "it": "Italian", "zh": "Chinese", "ja": "Japanese",
    "ko": "Korean", "ru": "Russian", "nl": "Dutch", "pl": "Polish",
    "tr": "Turkish", "cs": "Czech", "hu": "Hungarian", "ar": "Arabic",
    "hi": "Hindi", "ca": "Catalan", "sv": "Swedish",
}


def normalize_language(value: str) -> str:
    """One code per language: the ISO 639-1 code, without a region.

    Audiobookshelf filters by the exact string, so ``en``, ``en-US`` and
    ``eng`` would be three languages. A code Audify does not know is kept,
    lowercased, so nothing is lost.
    """
    text = (value or "").strip().lower()
    if not text:
        return ""
    if text in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[text]
    primary = re.split(r"[-_]", text, maxsplit=1)[0]
    return _LANGUAGE_ALIASES.get(primary, primary)


def language_name(code: str) -> str:
    """The English name of a language code, or an empty string."""
    return _LANGUAGE_NAMES.get(normalize_language(code), "")


_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SeriesEntry:
    """A series the book belongs to, with its position when known."""

    name: str
    sequence: Optional[str] = None

    def label(self) -> str:
        """Audiobookshelf's series notation: ``Name #N`` or ``Name``."""
        return f"{self.name} #{self.sequence}" if self.sequence else self.name


METADATA_FIELDS = (
    "title",
    "subtitle",
    "authors",
    "narrators",
    "series",
    "genres",
    "tags",
    "published_date",
    "publisher",
    "description",
    "isbn",
    "language",
)


@dataclass
class BookMetadata:
    """Identity of one book. Empty fields stay empty, never placeholders."""

    title: str = ""
    subtitle: str = ""
    authors: list[str] = field(default_factory=list)
    narrators: list[str] = field(default_factory=list)
    series: list[SeriesEntry] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    published_date: str = ""
    publisher: str = ""
    description: str = ""
    isbn: str = ""
    language: str = ""
    # Where each non-empty field came from: "override", "ebook", a catalogue's
    # name, or "llm". Recorded in the Item manifest, not in any carrier.
    provenance: dict[str, str] = field(default_factory=dict, compare=False)

    def filled_fields(self) -> list[str]:
        """Names of the metadata fields that currently hold a value."""
        return [name for name in METADATA_FIELDS if getattr(self, name)]

    def mark(self, source: str, names: Optional[Iterable[str]] = None) -> None:
        """Record *source* as the provenance of *names* (default: every filled
        field that has no provenance yet)."""
        for name in names if names is not None else self.filled_fields():
            if getattr(self, name) and name not in self.provenance:
                self.provenance[name] = source

    @property
    def published_year(self) -> str:
        """The four-digit year of ``published_date``, or an empty string."""
        match = re.search(r"\d{4}", self.published_date)
        return match.group(0) if match else ""

    def m4b_tags(
        self, track: Optional[int] = None, total_tracks: Optional[int] = None
    ) -> dict[str, str]:
        """Tags to embed in an M4B, using only standard MP4 (iTunes) keys.

        Keys outside the iTunes atom set (language, publisher, ISBN,
        subtitle) are left to ``metadata.json``. Writing them into the M4B
        needs FFmpeg's ``use_metadata_tags``, which replaces the iTunes
        atoms that other players read.
        """
        tags: dict[str, str] = {}
        if self.title:
            tags["title"] = self.title
            tags["album"] = self.title
        if self.authors:
            joined = ", ".join(self.authors)
            tags["artist"] = joined
            tags["album_artist"] = joined
        if self.narrators:
            tags["composer"] = ", ".join(self.narrators)
        if self.published_year:
            tags["date"] = self.published_year
        if self.genres:
            tags["genre"] = ", ".join(self.genres)
        if self.description:
            tags["comment"] = self.description
            tags["description"] = self.description
        if self.series:
            first = self.series[0]
            tags["show"] = first.name
            tags["grouping"] = first.name
            if first.sequence:
                tags["episode_id"] = first.sequence
        if track is not None:
            tags["track"] = f"{track}/{total_tracks}" if total_tracks else str(track)
        return tags


def _first(values: Iterable[tuple[Any, dict]]) -> str:
    for value, _attrs in values:
        if value and str(value).strip():
            return _clean(str(value))
    return ""


def _clean(text: str) -> str:
    """Strip markup and collapse whitespace (OPF descriptions are often HTML)."""
    text = html.unescape(_TAG_RE.sub(" ", text))
    # Soft hyphens are typesetting marks, invisible until they are not.
    text = text.replace("\u00ad", "")
    return _WS_RE.sub(" ", text).strip()


OPF_NS = "http://www.idpf.org/2007/opf"


def _is_sort_form(surname: str, given: str) -> bool:
    """Whether "A, B" is one person's ``Surname, Given`` rather than two names.

    A one-word surname or a one-word given name ("García Márquez, Gabriel")
    reads as a sort form, and so do given names that are initials plus at
    most one full word ("Smith, J. R.", "Smith, John R."). Two full names
    ("Ann One, Bob Two", "Isaac Asimov, Arthur C. Clarke") read as a list.
    """
    words = given.split()
    full_words = [w for w in words if not _INITIAL_RE.fullmatch(w)]
    return (
        len(surname.split()) == 1
        or len(words) == 1
        or (len(full_words) < len(words) and len(full_words) <= 1)
    )


def _split_names(value: str) -> list[str]:
    """Display names from one dc:creator value.

    Handles what real EPUBs put there: a relator code ``(frw)``, a role word
    (``organização``, ``edited by``), several names joined by ``;``, ``,``,
    ``and`` or ``&``, and the sort form ``Surname, Given``.
    """
    text = _RELATOR_RE.sub(" ", _clean(value)).strip()
    text = _ROLE_PREFIX_RE.sub("", text)
    # "and"/"&" join people, so split on them before reading commas, which
    # are either a list or one person's "Surname, Given".
    chunks = [
        c for part in text.split(";") for c in _NAME_LIST_RE.split(part)
    ]
    names: list[str] = []
    for chunk in chunks:
        chunk = chunk.strip(" ,;")
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.split(",") if p.strip()]
        suffix = ""
        if len(parts) >= 2 and parts[-1].lower() in _SUFFIXES:
            suffix = parts.pop()
        if len(parts) == 1:
            pieces = [f"{parts[0]}, {suffix}" if suffix else parts[0]]
        elif len(parts) == 2 and _is_sort_form(parts[0], parts[1]):
            # "Crosby, Alfred W." / "García Márquez, Gabriel"
            name = f"{parts[1]} {parts[0]}"
            pieces = [f"{name}, {suffix}" if suffix else name]
        else:
            pieces = parts + ([suffix] if suffix else [])
        names += pieces
    return names


def _authors(book: epub.EpubBook) -> list[str]:
    """dc:creator entries that are authors, split and tidied.

    Creators with an OPF role other than ``aut`` (translator, editor,
    illustrator) are not authors, except that editors stand in when the book
    names no author (an edited volume). Name clean-up is in
    :func:`_split_names`.
    """
    # EPUB 3 states roles in <meta refines="#id" property="role">; EPUB 2 in
    # an opf:role attribute on the creator itself.
    refined: dict[str, str] = {}
    all_meta = getattr(book, "metadata", None)
    for namespace in (OPF_NS, None):
        section = all_meta.get(namespace) if isinstance(all_meta, dict) else None
        entries = section.get("meta", []) if isinstance(section, dict) else []
        for value, attrs in entries:
            attrs = attrs if isinstance(attrs, dict) else {}
            if attrs.get("property") == "role" and attrs.get("refines") and value:
                refined[str(attrs["refines"]).lstrip("#")] = str(value)
    authors: list[str] = []
    editors: list[str] = []
    for value, attrs in _dc(book, "creator"):
        if not value:
            continue
        attrs = attrs or {}
        role = refined.get(str(attrs.get("id", "")), "") or next(
            (str(v) for k, v in attrs.items() if str(k).endswith("role")), ""
        )
        role = role.lower()
        if role and role != "aut":
            target = editors if role in _EDITOR_ROLES else None
        else:
            target = authors
        if target is None:
            continue
        for name in _split_names(str(value)):
            if name not in target:
                target.append(name)
    return authors or editors


def _dc(book: epub.EpubBook, name: str) -> list[tuple[Any, dict]]:
    try:
        return list(book.get_metadata("DC", name) or [])
    except (KeyError, AttributeError, TypeError):
        return []


def _opf_meta(book: epub.EpubBook) -> list[tuple[Any, dict]]:
    try:
        return list(book.get_metadata("OPF", "meta") or [])
    except (KeyError, AttributeError, TypeError):
        return []


def _isbn(book: epub.EpubBook) -> str:
    for value, attrs in _dc(book, "identifier"):
        raw = str(value or "")
        scheme = " ".join(str(v) for v in (attrs or {}).values()).lower()
        if "isbn" not in scheme and "isbn" not in raw.lower():
            if not re.fullmatch(r"(urn:)?[\d-]{10,17}[\dXx]?", raw.strip()):
                continue
        match = _ISBN_RE.search(raw)
        if match:
            digits = re.sub(r"[^\dXx]", "", match.group(0)).upper()
            if len(digits) in (10, 13):
                return digits
    return ""


def _series(book: epub.EpubBook) -> list[SeriesEntry]:
    """Calibre ``calibre:series`` metas, or EPUB 3 ``belongs-to-collection``."""
    metas = _opf_meta(book)
    by_name = {
        str((attrs or {}).get("name", "")): str((attrs or {}).get("content", ""))
        for _value, attrs in metas
        if attrs and attrs.get("name")
    }
    name = by_name.get("calibre:series", "").strip()
    if name:
        index = by_name.get("calibre:series_index", "").strip()
        if index.endswith(".0"):
            index = index[:-2]
        return [SeriesEntry(name=name, sequence=index or None)]

    collections: dict[str, SeriesEntry] = {}
    positions: dict[str, str] = {}
    for value, attrs in metas:
        attrs = attrs or {}
        prop = attrs.get("property", "")
        if prop == "belongs-to-collection" and value:
            collections[attrs.get("id", str(value))] = SeriesEntry(_clean(str(value)))
        elif prop == "group-position" and value:
            positions[str(attrs.get("refines", "")).lstrip("#")] = str(value).strip()
    return [
        SeriesEntry(entry.name, positions.get(key))
        for key, entry in collections.items()
    ]


def book_metadata_from_epub(
    book: epub.EpubBook, narrators: Optional[list[str]] = None
) -> BookMetadata:
    """Build Book metadata from an EPUB's OPF.

    Args:
        book: The parsed EPUB.
        narrators: The Narrator, as ``Engine (voice)``. There is never a human
            narrator, so the caller supplies it from the TTS settings.
    """
    metadata = BookMetadata(
        title=_first(_dc(book, "title")),
        authors=_authors(book),
        narrators=list(narrators or []),
        series=_series(book),
        genres=[_clean(str(v)) for v, _ in _dc(book, "subject") if v],
        published_date=_first(_dc(book, "date")),
        publisher=_first(_dc(book, "publisher")),
        description=_first(_dc(book, "description")),
        isbn=_isbn(book),
        language=normalize_language(_first(_dc(book, "language"))),
    )
    metadata.mark("ebook", [f for f in metadata.filled_fields() if f != "narrators"])
    metadata.mark("audify", ["narrators"])
    return metadata


def narrator_label(
    engine: str, voice: Optional[str], model: Optional[str] = None
) -> str:
    """The Narrator, ``Engine (voice)``, for example ``Kokoro (af_bella)``.

    The ``kokoro`` provider is any Kokoro-compatible speech API, so its
    *model* names the engine actually speaking: ``phonon:40m-pt`` through
    Ollama is ``Phonon (Isadora)``. Other providers ignore *model*.
    """
    name = engine.strip() if engine else ""
    if name.lower() == "kokoro" and model and model.strip():
        # "phonon:40m-pt" -> "phonon"; "hf.co/someone/fancy-tts:q8" -> "fancy-tts"
        name = model.strip().split(":", 1)[0].rsplit("/", 1)[-1] or name
    pretty = name.capitalize() if name else "TTS"
    return f"{pretty} ({voice})" if voice else pretty


# ``Engine (voice)``: an engine, then a voice in brackets, and nothing else.
_NARRATOR_LABEL_RE = re.compile(r"^[^()]+\([^()]+\)$")


def looks_like_narrator(label: str) -> bool:
    """Whether *label* has the shape :func:`narrator_label` writes.

    Used to warn about a hand-typed Narrator rather than to refuse one: a
    book made by an older Audify may genuinely name a voice today's
    configuration cannot produce, and rebuilding the label from current
    settings would be a guess.
    """
    return bool(_NARRATOR_LABEL_RE.match(label.strip()))


def title_from_filename(path: Path) -> str:
    """A readable title from a file name: ``the_wandering-earth`` becomes
    ``The Wandering Earth``. Used only when the source has no title."""
    words = re.sub(r"[_\-.]+", " ", Path(path).stem).split()
    # Lowercase words are capitalised; "NLP" and "iPhone" keep their casing.
    return " ".join(w if w != w.lower() else w.capitalize() for w in words)


_PDF_PLACEHOLDERS = {"untitled", "untitled document", "anonymous", "unknown", "user"}
# Stand-ins that stand for a title in data already written to disk: a PDF
# generator's default in an info dictionary, and the sentinel older runs wrote
# into work folder names and metadata when an OPF declared no title. Readers
# hand over an empty title now, so nothing produces the sentinel; it is still
# read, because the folders and the metadata it named are still out there.
_PLACEHOLDER_TITLES = _PDF_PLACEHOLDERS | {"missing title"}


def is_placeholder_title(title: str) -> bool:
    """Whether *title* stands in for a title rather than being one."""
    return title.strip().casefold() in _PLACEHOLDER_TITLES


def work_folder_name(title: str, source: Path) -> str:
    """The name of the work folder a run over *source* keeps its files in.

    Every entry point names it from the book's title, so one book has one
    work folder, one set of scripts and episodes and one
    ``metadata.override.json``, whichever command made it. A reader that
    found no title hands over a stand-in, which would gather every titleless
    book into one folder, so the source's own file name names it instead.
    """
    chosen = title.strip()
    if not chosen or is_placeholder_title(chosen):
        chosen = Path(source).stem
    return get_file_name_title(chosen)


def book_metadata_from_pdf(
    path: Path, narrators: Optional[list[str]] = None
) -> BookMetadata:
    """Book metadata from a PDF's info dictionary (Title, Author, Subject,
    Keywords). An empty dictionary yields a file-name title; enrichment fills
    the rest."""
    import pypdf

    info: dict[str, str] = {}
    try:
        with open(path, "rb") as f:
            raw: Any = pypdf.PdfReader(f).metadata or {}
            # Resolve while the file is open: an indirect value is read from
            # the stream on first use. A PDF null means the field is absent.
            for key in ("/Title", "/Author", "/Subject", "/Keywords"):
                value = raw.get(key)
                if isinstance(value, pypdf.generic.IndirectObject):
                    value = value.get_object()
                if value is not None and not isinstance(
                    value, pypdf.generic.NullObject
                ):
                    info[key] = str(value).strip()
    except Exception as e:
        logger.warning(f"Could not read PDF metadata from {path}: {e}")

    def text(key: str) -> str:
        value = info.get(key, "")
        # PDF generators fill unset fields with placeholders.
        return "" if value.casefold() in _PDF_PLACEHOLDERS else value

    authors = [
        a.strip()
        for a in re.split(r";|\band\b|&", text("/Author"), flags=re.IGNORECASE)
        if a.strip()
    ]
    keywords = [k.strip() for k in re.split(r"[;,]", text("/Keywords")) if k.strip()]
    title = text("/Title")
    # Word processors write the document file name as the title.
    if re.match(r"(?i)^microsoft word\s*-|.*\.(docx?|pdf|tex|odt)$", title):
        title = ""
    metadata = BookMetadata(
        title=title,
        authors=authors,
        description=text("/Subject"),
        tags=keywords,
        narrators=list(narrators or []),
    )
    metadata.mark("ebook", [f for f in metadata.filled_fields() if f != "narrators"])
    metadata.mark("audify", ["narrators"])
    if not metadata.title:
        metadata.title = title_from_filename(path)
        metadata.mark("filename", ["title"])
    return metadata
