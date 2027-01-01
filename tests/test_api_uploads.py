"""An upload is checked before it is stored, and bounded while it is.

The counting tests below are the acceptance of issue #99: a body whose suffix
audify cannot narrate is refused before a byte of it is read, and a body above
the configured maximum is refused with 413, leaving nothing behind.
"""

import ast
import inspect
import io
from typing import Optional

import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient

from audify.api import app as app_module
from audify.api.app import app
from audify.api.uploads import ALLOWED_UPLOAD_SUFFIXES, UPLOAD_CHUNK_BYTES, store_upload
from audify.utils.constants import max_upload_bytes_default

client = TestClient(app)


class CountingBody(io.BytesIO):
    """An upload body that records how much of itself was read."""

    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.bytes_read = 0

    def read(self, size: Optional[int] = -1, /) -> bytes:
        chunk = super().read(size)
        self.bytes_read += len(chunk)
        return chunk


def _upload(name: str, payload: bytes) -> tuple[UploadFile, CountingBody]:
    body = CountingBody(payload)
    return UploadFile(file=body, filename=name), body


# ---------------------------------------------------------------------------
# Checked before it is stored
# ---------------------------------------------------------------------------


def test_an_unsupported_suffix_is_refused_before_a_byte_is_read(tmp_path):
    """A 10,000 byte payload.bin used to be written whole, then answered 400."""
    upload, body = _upload("payload.bin", b"x" * 10_000)

    with pytest.raises(HTTPException) as refused:
        store_upload(upload, tmp_path)

    assert refused.value.status_code == 400
    assert body.bytes_read == 0
    assert list(tmp_path.iterdir()) == []


def test_an_upload_with_no_file_name_is_refused(tmp_path):
    upload, body = _upload("", b"x" * 10)

    with pytest.raises(HTTPException) as refused:
        store_upload(upload, tmp_path)

    assert refused.value.status_code == 400
    assert body.bytes_read == 0
    assert list(tmp_path.iterdir()) == []


def test_a_suffix_in_capitals_is_the_same_suffix(tmp_path):
    upload, _ = _upload("BOOK.EPUB", b"epub bytes")

    stored = store_upload(upload, tmp_path)

    assert stored == tmp_path / "input.epub"
    assert stored.read_bytes() == b"epub bytes"


def test_the_allowed_suffixes_are_the_two_audify_narrates():
    assert ALLOWED_UPLOAD_SUFFIXES == (".epub", ".pdf")


# ---------------------------------------------------------------------------
# Bounded while it is stored
# ---------------------------------------------------------------------------


def test_a_body_over_the_limit_is_refused_and_leaves_nothing(tmp_path):
    upload, body = _upload("book.epub", b"x" * 1024)

    with pytest.raises(HTTPException) as refused:
        store_upload(upload, tmp_path, max_bytes=512)

    assert refused.value.status_code == 413
    # The copy stops within one read of the limit, however long the body is.
    assert body.bytes_read <= 512 + UPLOAD_CHUNK_BYTES
    assert list(tmp_path.iterdir()) == []


def test_a_body_at_the_limit_is_stored_whole(tmp_path):
    upload, _ = _upload("book.epub", b"x" * 512)

    stored = store_upload(upload, tmp_path, max_bytes=512)

    assert stored.stat().st_size == 512


def test_the_limit_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIFY_MAX_UPLOAD_BYTES", "64")
    upload, _ = _upload("book.epub", b"x" * 65)

    with pytest.raises(HTTPException) as refused:
        store_upload(upload, tmp_path)

    assert refused.value.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_the_default_limit_fits_a_real_book():
    """512 MiB: larger than any real EPUB or PDF, smaller than a disk."""
    assert max_upload_bytes_default() == 512 * 1024 * 1024


def test_a_nonsense_limit_falls_back_to_the_default(monkeypatch):
    monkeypatch.setenv("AUDIFY_MAX_UPLOAD_BYTES", "plenty")

    assert max_upload_bytes_default() == 512 * 1024 * 1024


def test_a_limit_that_accepts_nothing_falls_back_to_the_default(monkeypatch):
    """A limit of zero or less would refuse every book, so it is refused."""
    monkeypatch.setenv("AUDIFY_MAX_UPLOAD_BYTES", "0")

    assert max_upload_bytes_default() == 512 * 1024 * 1024


# ---------------------------------------------------------------------------
# Through the endpoints
# ---------------------------------------------------------------------------


def test_synthesize_refuses_a_body_over_the_limit(monkeypatch):
    monkeypatch.setenv("AUDIFY_MAX_UPLOAD_BYTES", "128")

    response = client.post(
        "/synthesize",
        files={"file": ("book.epub", io.BytesIO(b"x" * 4096), "application/epub+zip")},
    )

    assert response.status_code == 413


def test_audiobook_refuses_a_body_over_the_limit(monkeypatch):
    monkeypatch.setenv("AUDIFY_MAX_UPLOAD_BYTES", "128")

    response = client.post(
        "/audiobook",
        files={"file": ("book.epub", io.BytesIO(b"x" * 4096), "application/epub+zip")},
    )

    assert response.status_code == 413


def _bin_upload() -> tuple[str, io.BytesIO, str]:
    """A body audify cannot narrate, fresh for each request."""
    return ("payload.bin", io.BytesIO(b"x" * 4096), "application/octet-stream")


def test_both_endpoints_refuse_an_unsupported_suffix():
    for path in ("/synthesize", "/audiobook"):
        response = client.post(path, files={"file": _bin_upload()})

        assert response.status_code == 400, path


# ---------------------------------------------------------------------------
# One helper, once
# ---------------------------------------------------------------------------


def _calls_in(function: ast.FunctionDef) -> list[str]:
    """The names of the plain functions *function* calls."""
    return [
        node.func.id
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]


def test_both_endpoints_store_their_upload_through_the_one_helper():
    """There is no second copy of the save and validate sequence.

    The endpoints translate a request in and out; storing a body, checking
    its suffix and bounding its size is one decision, made in
    ``audify.api.uploads`` and nowhere else.
    """
    source = inspect.getsource(app_module)
    functions = {
        node.name: node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef)
    }

    for endpoint in ("synthesize", "create_audiobook"):
        assert _calls_in(functions[endpoint]).count("store_upload") == 1, endpoint

    assert "copyfileobj" not in source
    assert not hasattr(app_module, "_save_upload")
    assert not hasattr(app_module, "_validate_extension")
