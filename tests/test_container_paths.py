"""Tests for mapping typed paths onto a container's data mount.

Every case drives the public functions of
``audify.runtime.container_paths`` with roots injected under tmp_path,
including the container marker file, so nothing private and no module
constant is patched.
"""

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from audify.runtime.container_paths import (
    DataRoots,
    resolve_paths,
    stage_input,
    sync_output,
)

LOGGER = logging.getLogger("test")


@pytest.fixture
def roots(tmp_path: Path) -> DataRoots:
    """Roots of a pretend container, mount, app root and marker included."""
    data = tmp_path / "container_data"
    data.mkdir()
    app = tmp_path / "app"
    app.mkdir()
    marker = tmp_path / "dockerenv"
    marker.touch()
    return DataRoots(data=data, app=app, marker=marker)


def test_without_the_marker_nothing_is_mapped(tmp_path: Path) -> None:
    """Outside a container the typed paths are returned unchanged."""
    data = tmp_path / "container_data"
    data.mkdir()
    host_roots = DataRoots(data=data, app=tmp_path, marker=tmp_path / "absent")

    resolved = resolve_paths("/host/book.epub", "out", roots=host_roots)

    assert host_roots.in_container() is False
    assert resolved == ("/host/book.epub", "out")


def test_without_the_mount_nothing_is_mapped(tmp_path: Path) -> None:
    """A marker without the shared mount is not a mapped container."""
    marker = tmp_path / "dockerenv"
    marker.touch()
    unmounted = DataRoots(data=tmp_path / "absent", app=tmp_path, marker=marker)

    assert unmounted.in_container() is False
    assert resolve_paths("/host/book.epub", None, roots=unmounted) == (
        "/host/book.epub",
        None,
    )


def test_input_path_is_mapped_through_the_data_marker(roots: DataRoots) -> None:
    """A host path holding /data/ is mapped onto the mount."""
    (roots.data / "ebooks").mkdir()
    mapped_input = roots.data / "ebooks" / "book.pdf"
    mapped_input.write_bytes(b"pdf-bytes")

    resolved = resolve_paths(
        "/home/user/workspace/data/ebooks/book.pdf", None, roots=roots
    )

    assert resolved.input_path == str(mapped_input)


def test_input_path_falls_back_to_the_ebooks_folder(roots: DataRoots) -> None:
    """An absolute path with no marker is looked up by name under ebooks."""
    (roots.data / "ebooks").mkdir()
    target = roots.data / "ebooks" / "book.epub"
    target.write_bytes(b"epub")

    resolved = resolve_paths("/absolute/book.epub", None, roots=roots)

    assert resolved.input_path == str(target)


def test_input_path_that_matches_nothing_is_returned_unchanged(
    roots: DataRoots,
) -> None:
    """A path no candidate explains stays as the user typed it."""
    resolved = resolve_paths("/absolute/missing.epub", None, roots=roots)

    assert resolved.input_path == "/absolute/missing.epub"


def test_relative_input_path_is_looked_up_under_the_mount(
    roots: DataRoots,
) -> None:
    """A bare file name is searched for under the mount's ebooks folder."""
    (roots.data / "ebooks").mkdir()
    target = roots.data / "ebooks" / "relative_only_book.epub"
    target.write_bytes(b"epub")

    resolved = resolve_paths("relative_only_book.epub", None, roots=roots)

    assert resolved.input_path == str(target)


def test_absolute_input_path_falls_back_to_the_app_root(
    roots: DataRoots,
) -> None:
    """An absolute path is also looked up by name under the app root."""
    target = roots.app / "book.epub"
    target.write_bytes(b"epub")

    resolved = resolve_paths("/absolute/book.epub", None, roots=roots)

    assert resolved.input_path == str(target)


def test_relative_input_path_is_looked_up_under_the_app_root(
    roots: DataRoots,
) -> None:
    """A relative path is tried under the app root before the mount."""
    (roots.app / "ebooks").mkdir()
    target = roots.app / "ebooks" / "book.epub"
    target.write_bytes(b"epub")

    resolved = resolve_paths("ebooks/book.epub", None, roots=roots)

    assert resolved.input_path == str(target)


def test_existing_input_path_is_not_searched_for(roots: DataRoots) -> None:
    """A path that already exists is taken as it is."""
    existing = roots.data / "book.epub"
    existing.write_bytes(b"epub")

    resolved = resolve_paths(str(existing), None, roots=roots)

    assert resolved.input_path == str(existing)


def test_default_output_becomes_the_shared_output_root(roots: DataRoots) -> None:
    """Without --output a container run writes into the shared mount."""
    resolved = resolve_paths("/absolute/book.epub", None, roots=roots)

    assert resolved.output_path == str(roots.output_root)
    assert roots.output_root.exists()


def test_output_path_is_mapped_through_the_data_marker(roots: DataRoots) -> None:
    """A host output path holding /data/ is mapped onto the mount."""
    resolved = resolve_paths(
        "/absolute/book.epub", "/home/user/data/output/book", roots=roots
    )

    assert resolved.output_path == str(roots.data / "output/book")


def test_relative_output_path_lands_under_the_output_root(
    roots: DataRoots,
) -> None:
    """A relative output path is taken as relative to the shared output."""
    resolved = resolve_paths("/absolute/book.epub", "my_book", roots=roots)

    assert resolved.output_path == str(roots.output_root / "my_book")


def test_absolute_output_path_without_a_marker_is_kept(roots: DataRoots) -> None:
    """An absolute output path that explains nothing is left alone."""
    resolved = resolve_paths("/absolute/book.epub", "/some/abs/path", roots=roots)

    assert resolved.output_path == "/some/abs/path"


def test_existing_output_path_is_kept(roots: DataRoots) -> None:
    """An output path that already exists needs no mapping."""
    existing = roots.data / "already_there"
    existing.mkdir()

    resolved = resolve_paths("/absolute/book.epub", str(existing), roots=roots)

    assert resolved.output_path == str(existing)


def test_stage_input_copies_a_file_from_outside_the_mount(
    roots: DataRoots, tmp_path: Path
) -> None:
    """A file input outside the mount is copied into the input root."""
    external_input = tmp_path / "outside.pdf"
    external_input.write_bytes(b"outside-bytes")

    staged = stage_input(external_input, roots=roots, logger=LOGGER)

    assert staged == roots.input_root / "outside.pdf"
    assert staged.read_bytes() == b"outside-bytes"


def test_stage_input_copies_a_directory_from_outside_the_mount(
    roots: DataRoots, tmp_path: Path
) -> None:
    """A directory input outside the mount is copied whole."""
    source = tmp_path / "mybooks"
    source.mkdir()
    (source / "a.txt").write_text("hello")

    staged = stage_input(source, roots=roots, logger=LOGGER)

    assert staged == roots.input_root / "mybooks"
    assert (staged / "a.txt").read_text() == "hello"


def test_stage_input_leaves_an_input_already_on_the_mount(
    roots: DataRoots,
) -> None:
    """An input that already lives on the mount is not copied."""
    inside = roots.data / "book.epub"
    inside.write_bytes(b"epub")

    assert stage_input(inside, roots=roots, logger=LOGGER) == inside


def test_stage_input_falls_back_when_the_copy_fails(
    roots: DataRoots, tmp_path: Path
) -> None:
    """A failed staging copy keeps the run on the original path."""
    external = tmp_path / "file.epub"
    external.write_bytes(b"data")

    with patch(
        "audify.runtime.container_paths.shutil.copy2",
        side_effect=OSError("disk full"),
    ):
        assert stage_input(external, roots=roots, logger=LOGGER) == external


def test_sync_output_copies_a_directory_into_the_output_root(
    roots: DataRoots, tmp_path: Path
) -> None:
    """Results produced outside the mount are copied into it."""
    external_output = tmp_path / "external_output"
    external_output.mkdir()
    (external_output / "episode_001.mp3").write_bytes(b"mp3-bytes")

    synced = sync_output(external_output, roots=roots, logger=LOGGER)

    assert synced == roots.output_root / "external_output"
    assert (synced / "episode_001.mp3").read_bytes() == b"mp3-bytes"


def test_sync_output_copies_a_single_file_into_the_output_root(
    roots: DataRoots, tmp_path: Path
) -> None:
    """A single artefact is copied as a file, not as a tree."""
    source = tmp_path / "book.m4b"
    source.write_bytes(b"m4b")

    synced = sync_output(source, roots=roots, logger=LOGGER)

    assert synced == roots.output_root / "book.m4b"
    assert synced.read_bytes() == b"m4b"


def test_sync_output_leaves_a_result_already_on_the_mount(
    roots: DataRoots,
) -> None:
    """A result already on the mount is reported where it is."""
    inside = roots.data / "output_dir"
    inside.mkdir()

    assert sync_output(inside, roots=roots, logger=LOGGER) == inside


def test_sync_output_falls_back_when_the_copy_fails(
    roots: DataRoots, tmp_path: Path
) -> None:
    """A failed sync still reports the artefact that was produced."""
    external = tmp_path / "output_dir"
    external.mkdir()
    (external / "ep.mp3").write_bytes(b"mp3")

    with patch(
        "audify.runtime.container_paths.shutil.copytree",
        side_effect=OSError("no space"),
    ):
        assert sync_output(external, roots=roots, logger=LOGGER) == external


def test_a_missing_path_is_neither_staged_nor_synced(roots: DataRoots) -> None:
    """Nothing is copied for a path that does not exist."""
    missing = roots.data.parent / "absent"

    assert stage_input(missing, roots=roots, logger=LOGGER) == missing
    assert sync_output(missing, roots=roots, logger=LOGGER) == missing
