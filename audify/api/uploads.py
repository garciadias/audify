"""Where an upload becomes a file on disk: checked first, bounded always.

Both POST endpoints store their upload through :func:`store_upload`, so the
checks happen once and in one order. The order matters: the suffix is read
from the request's own file name and refused before a single byte is copied,
because the body arrives before anyone has agreed to keep it, and a body
without a limit is a filesystem a stranger can fill (issue #99).
"""

from pathlib import Path
from typing import Optional

from fastapi import HTTPException, UploadFile

from audify.utils.constants import max_upload_bytes_default
from audify.utils.logging_utils import get_logger

logger = get_logger(__name__)

#: The file types audify narrates, and therefore the only bodies it stores.
ALLOWED_UPLOAD_SUFFIXES = (".epub", ".pdf")

#: How much of the body is read at a time. Small enough that a refused upload
#: overshoots its limit by at most this much, large enough to copy a real book
#: in a few hundred reads.
UPLOAD_CHUNK_BYTES = 1024 * 1024


def store_upload(
    upload: UploadFile,
    dest_dir: Path,
    *,
    allowed: tuple[str, ...] = ALLOWED_UPLOAD_SUFFIXES,
    max_bytes: Optional[int] = None,
) -> Path:
    """Store *upload* in *dest_dir* as ``input<suffix>`` and return its path.

    Args:
        upload: the request's file part.
        dest_dir: the request's temporary directory.
        allowed: suffixes that may be stored, lower case and with the dot.
        max_bytes: largest body accepted; the configured maximum
            (``AUDIFY_MAX_UPLOAD_BYTES``) when the caller names none.

    Raises:
        HTTPException: 400 when the file name's suffix is not in *allowed*,
            before anything is read; 413 when the body is larger than the
            limit, with the partial file removed.
    """
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=(f"Unsupported file type '{suffix}'. Allowed: {', '.join(allowed)}"),
        )

    limit = max_upload_bytes_default() if max_bytes is None else max_bytes
    dest = dest_dir / f"input{suffix}"
    try:
        _copy_bounded(upload, dest, limit)
    except HTTPException:
        # Nothing of a refused upload stays on disk, whether or not the
        # caller's temporary directory is cleaned up afterwards.
        dest.unlink(missing_ok=True)
        raise
    return dest


def _copy_bounded(upload: UploadFile, dest: Path, limit: int) -> None:
    """Copy the body to *dest* in bounded reads, refusing more than *limit*."""
    stored = 0
    with dest.open("wb") as out:
        while True:
            chunk = upload.file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                return
            stored += len(chunk)
            if stored > limit:
                logger.warning(
                    "Refusing an upload of more than %d bytes (%s)",
                    limit,
                    upload.filename,
                )
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"The upload is larger than the {limit} bytes this "
                        "service accepts (AUDIFY_MAX_UPLOAD_BYTES)"
                    ),
                )
            out.write(chunk)
