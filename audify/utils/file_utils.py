"""Filename cleaning for paths Audify writes."""

import hashlib
import re
import unicodedata

# One decision about how long a name written to disk may be. The Library
# publisher caps its own folder and file names against the same value
# (audify.library.publish.safe_name).
MAX_FILESYSTEM_NAME_BYTES = 120
_DOWNLOAD_SITE = re.compile(r"\b(?:z-?lib(?:rary)?|1lib)(?:\.?(?:sk|se|is|org))?\b")


def _is_non_latin(char: str) -> bool:
    """Decide the branch by what the character folds to, not by its name.

    A character whose compatibility form is pure ASCII (º to o, ² to 2,
    ½ to 1/2) carries no letter the legacy cleaner cannot handle, so it must
    keep the legacy treatment and the work folder an earlier run created.
    """
    if char.isascii() or not char.isalnum():
        return False
    if unicodedata.name(char, "").startswith("LATIN "):
        return False
    folded = unicodedata.normalize("NFKD", char)
    return any(c.isalnum() and not c.isascii() for c in folded)


def _unicode_slug(title: str) -> str:
    """Fold Latin accents without stripping the marks in letters like й and が."""
    letters: list[str] = []
    for char in unicodedata.normalize("NFC", title):
        if unicodedata.name(char, "").startswith("LATIN "):
            parts = unicodedata.normalize("NFKD", char)
            letters.extend(c for c in parts if not unicodedata.combining(c))
        else:
            letters.append(char)

    # Keep download-site labels in the same form as in existing work names.
    folded = _DOWNLOAD_SITE.sub(
        lambda match: match[0].replace(".", "").replace("-", ""), "".join(letters)
    )
    # A combining mark is not alphanumeric, so it has to be kept explicitly:
    # dropping it would both mangle Devanagari, Thai, vocalised Arabic and
    # pointed Hebrew titles and collapse distinct ones onto one work folder.
    kept = "".join(
        char if (char.isalnum() or unicodedata.category(char).startswith("M")) else "_"
        for char in folded
    )
    return re.sub(r"_+", "_", kept).strip("_")


def _bounded_work_name(slug: str, stem: str) -> str:
    """Disambiguate missing titles and titles that need clipping."""
    encoded = slug.encode("utf-8")
    # Use the stem while punctuation still separates adjacent site labels.
    # Already-clean work names also reach this point, because
    # adopt.find_old_outputs feeds the stem of a loose M4B back through
    # clean_file_name, so a stem that is nothing but site labels is read as
    # title-free whether it came from a download or from an earlier run.
    title = _DOWNLOAD_SITE.sub("", stem.lower().replace("_", " "))
    missing = not slug or not any(char.isalnum() for char in title)
    if not missing and len(encoded) <= MAX_FILESYSTEM_NAME_BYTES:
        return slug

    digest = hashlib.sha1(
        unicodedata.normalize("NFC", stem).encode("utf-8"), usedforsecurity=False
    ).hexdigest()[:10]
    if missing:
        return f"book_{digest}"

    limit = MAX_FILESYSTEM_NAME_BYTES - len(digest) - 1
    prefix = encoded[:limit].decode("utf-8", "ignore").rstrip("_")
    return f"{prefix}_{digest}"


def _legacy_ascii_name(lowered: str) -> str:
    """The naming policy work folders created before Unicode support used."""
    # Resume depends on the exact legacy treatment of Latin titles,
    # including underscores on either side of a removed character.
    cleaned = lowered.replace(" ", "_")

    # Replace accented characters with simple equivalents
    replacements = {
        "àáâãäå": "a",
        "èéêë": "e",
        "ìíîï": "i",
        "òóôõö": "o",
        "ùúûü": "u",
        "ñ": "n",
        "ç": "c",
    }

    for accented, simple in replacements.items():
        for char in accented:
            cleaned = cleaned.replace(char, simple)

    cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)

    # Collapse after the deletion, never before it: a separator between two
    # words ("Guerra e Paz - Liev Tolstoi") is removed between the
    # underscores that stood for its spaces, and collapsing first would leave
    # the two behind. The name would then clean to a different name, and
    # adopt, which cleans the stem of a loose M4B, would look for the book
    # under a name no run ever wrote.
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned.strip("_")


class PathManager:
    """Cleaning of names before they become files on disk."""

    @staticmethod
    def clean_file_name(file_name: str) -> str:
        """
        Build a non-empty work name for creation, resume and ebook matching.

        Selects between two naming policies. A stem that carries a letter the
        legacy cleaner cannot represent takes the Unicode policy
        (``_unicode_slug``); everything else keeps the ASCII policy work
        folders were created with (``_legacy_ascii_name``), so an
        in-progress book resumes in the folder it already has. Either slug is
        then bounded: a stem with no usable title becomes ``book_<digest>``,
        and a name over ``MAX_FILESYSTEM_NAME_BYTES`` is clipped and suffixed
        with a digest of the stem (taken in NFC, so a decomposed copy of the
        same title gets the same name). Either policy returns a name that
        cleans to itself, which adopt relies on for loose M4Bs.

        Args:
            file_name: Original file_name

        Returns:
            Non-empty cleaned file_name safe for filesystem use
        """
        lowered = file_name.lower()
        if not any(_is_non_latin(char) for char in lowered):
            return _bounded_work_name(_legacy_ascii_name(lowered), file_name)

        name = _bounded_work_name(_unicode_slug(lowered), file_name)
        if not any(_is_non_latin(char) for char in name):
            # Clipping a long mixed title can drop every non-Latin letter and
            # keep a Latin one the ASCII policy removes (ß). Cleaning that name
            # again, as adopt does for a loose M4B, would then take the ASCII
            # policy and give a different name, so give it that form now.
            name = _legacy_ascii_name(name)
        return name
