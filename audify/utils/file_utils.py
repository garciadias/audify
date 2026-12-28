"""
Shared file and path utilities for common file operations.

This module provides utilities for path validation, directory creation,
and other file operations that are repeated across modules.
"""

import hashlib
import logging
import re
import tempfile
import unicodedata
from pathlib import Path

logger = logging.getLogger(__name__)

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

    # Replace multiple underscores with single underscore
    cleaned = re.sub(r"_+", "_", cleaned)

    # Remove leading and trailing underscores
    cleaned = cleaned.strip("_")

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
    return cleaned.strip("_")


class PathManager:
    """Utility class for common path and file operations."""

    @staticmethod
    def ensure_directory_exists(path: Path, create_parents: bool = True) -> Path:
        """
        Ensure that a directory exists, creating it if necessary.

        Args:
            path: Path to the directory
            create_parents: Whether to create parent directories

        Returns:
            The path (for chaining)

        Raises:
            OSError: If directory creation fails
        """
        if not path.exists():
            logger.info(f"Creating directory: {path}")
            path.mkdir(parents=create_parents, exist_ok=True)
        return path

    @staticmethod
    def validate_file_exists(file_path: Path) -> Path:
        """
        Validate that a file exists.

        Args:
            file_path: Path to the file

        Returns:
            The path (for chaining)

        Raises:
            FileNotFoundError: If the file doesn't exist
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        return file_path

    @staticmethod
    def create_temp_directory(prefix: str = "audify_") -> Path:
        """
        Create a temporary directory with a specific prefix.

        Args:
            prefix: Prefix for the temporary directory name

        Returns:
            Path to the created temporary directory
        """
        temp_dir = Path(tempfile.mkdtemp(prefix=prefix))
        logger.debug(f"Created temporary directory: {temp_dir}")
        return temp_dir

    @staticmethod
    def setup_output_paths(
        base_dir: Path,
        title: str,
        file_extension: str = ".m4b",
    ) -> tuple[Path, Path, Path, Path]:
        """
        Set up standard output paths for audiobook creation.

        Args:
            base_dir: Base output directory
            title: Title for the audiobook (used for directory and file names)
            file_extension: Extension for the final output file

        Returns:
            Tuple of (audiobook_path, metadata_path, final_path, temp_path)
        """
        PathManager.ensure_directory_exists(base_dir)

        audiobook_path = base_dir / title
        PathManager.ensure_directory_exists(audiobook_path)

        metadata_path = audiobook_path / "chapters.txt"
        final_path = audiobook_path / f"{title}{file_extension}"
        temp_path = audiobook_path / f"{title}.tmp{file_extension}"

        logger.info(f"Output directory set to: {audiobook_path}")
        return audiobook_path, metadata_path, final_path, temp_path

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
        same title gets the same name). A name the Unicode policy returns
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
            name = re.sub(r"_+", "_", _legacy_ascii_name(name))
        return name

    @staticmethod
    def safe_remove_file(file_path: Path, missing_ok: bool = True) -> bool:
        """
        Safely remove a file with error handling.

        Args:
            file_path: Path to the file to remove
            missing_ok: If True, don't raise error if file doesn't exist

        Returns:
            True if file was removed or didn't exist, False if removal failed
        """
        try:
            file_path.unlink(missing_ok=missing_ok)
            logger.debug(f"Removed file: {file_path}")
            return True
        except Exception as e:
            logger.warning(f"Failed to remove file {file_path}: {e}")
            return False

    @staticmethod
    def get_available_file_name(
            directory: Path, base_name: str, extension: str
        ) -> Path:
        """
        Get an available file_name by adding a counter if the file exists.

        Args:
            directory: Directory where the file will be created
            base_name: Base name for the file
            extension: File extension (with or without leading dot)

        Returns:
            Path to an available file_name
        """
        if extension and not extension.startswith("."):
            extension = f".{extension}"

        counter = 0
        while True:
            if counter == 0:
                file_name = f"{base_name}{extension}"
            else:
                file_name = f"{base_name}_{counter}{extension}"

            file_path = directory / file_name
            if not file_path.exists():
                return file_path

            counter += 1
            if counter > 1000:  # Safety limit
                raise ValueError("Could not find available file_name")
