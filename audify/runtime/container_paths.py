"""Map the paths a user types onto a container's shared data mount.

The audify image mounts the host's data folder at /app/data, so a host
path such as /home/me/books/data/ebooks/book.epub exists inside the
container only as /app/data/ebooks/book.epub. This module turns the
typed paths into paths that exist in the container, copies inputs that
live outside the mount into it, and copies finished artefacts back into
it so the host can see them. Outside a container every function returns
its argument unchanged.

The roots are parameters, not module constants, so a deployment with
another layout (and a test) passes its own roots instead of patching
this module.
"""

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Optional

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DataRoots:
    """The directories a containerised run shares with its host.

    Attributes:
        data: The mount both sides see (``/app/data`` in audify's image).
        app: The working copy of the application tree, searched for
            inputs named relative to it.
        marker: The file whose presence means "this is a container";
            Docker and Podman both create ``/.dockerenv``.
    """

    data: Path = field(default_factory=lambda: Path("/app/data"))
    app: Path = field(default_factory=lambda: Path("/app"))
    marker: Path = field(default_factory=lambda: Path("/.dockerenv"))

    @property
    def input_root(self) -> Path:
        """Where inputs are staged so the host can see what ran."""
        return self.data / "input"

    @property
    def output_root(self) -> Path:
        """Where results are published so the host can collect them."""
        return self.data / "output"

    def in_container(self) -> bool:
        """Return True when this process runs in a container with the mount."""
        return self.marker.exists() and self.data.exists()


#: The roots of audify's own image, used when no others are given.
CONTAINER_ROOTS = DataRoots()


class ResolvedPaths(NamedTuple):
    """The input and output paths a run should actually use."""

    input_path: str
    output_path: Optional[str]


def resolve_paths(
    input_path: str,
    output_path: Optional[str],
    roots: DataRoots = CONTAINER_ROOTS,
    logger: logging.Logger = _LOGGER,
) -> ResolvedPaths:
    """Map a typed input and output onto the roots a run can reach.

    Args:
        input_path: The input path as the user typed it.
        output_path: The output path as the user typed it, or None for
            the default (which in a container is the shared output root).
        roots: The container directories to map onto.
        logger: Where to report the mappings that were applied.

    Returns:
        The paths to use, unchanged outside a container.
    """
    return ResolvedPaths(
        _resolve_input(input_path, roots, logger),
        _resolve_output(output_path, roots, logger),
    )


def stage_input(
    path: Path,
    roots: DataRoots = CONTAINER_ROOTS,
    logger: logging.Logger = _LOGGER,
) -> Path:
    """Copy an input that lives outside the mount into it.

    Returns the staged copy, or the original path when there is nothing
    to stage or the copy fails.
    """
    if not roots.in_container() or not path.exists():
        return path

    resolved = path.resolve()
    if resolved.is_relative_to(roots.data):
        return resolved

    try:
        roots.input_root.mkdir(parents=True, exist_ok=True)
        staged_path = roots.input_root / resolved.name

        if resolved.is_dir():
            shutil.copytree(resolved, staged_path, dirs_exist_ok=True)
        else:
            shutil.copy2(resolved, staged_path)
    except OSError as e:
        logger.warning(
            f"Failed to stage input to {roots.input_root}: {e}. "
            "Falling back to original path."
        )
        return path

    logger.info(f"Staged input for host visibility: {resolved} -> {staged_path}")
    return staged_path


def sync_output(
    path: Path,
    roots: DataRoots = CONTAINER_ROOTS,
    logger: logging.Logger = _LOGGER,
) -> Path:
    """Copy a finished artefact into the mount so the host can see it.

    Returns the host visible copy, or the original path when there is
    nothing to copy or the copy fails.
    """
    if not roots.in_container() or not path.exists():
        return path

    resolved = path.resolve()
    if resolved.is_relative_to(roots.data):
        return resolved

    try:
        roots.output_root.mkdir(parents=True, exist_ok=True)
        target = roots.output_root / resolved.name

        if resolved.is_dir():
            shutil.copytree(resolved, target, dirs_exist_ok=True)
        else:
            shutil.copy2(resolved, target)
    except OSError as e:
        logger.warning(
            f"Failed to sync output to {roots.output_root}: {e}. "
            "Returning original path."
        )
        return path

    logger.info(f"Copied output artifact to host-visible path: {target}")
    return target


def _resolve_input(
    path_str: str,
    roots: DataRoots,
    logger: logging.Logger,
) -> str:
    """Return the first candidate for a typed input path that exists."""
    raw_path = Path(path_str).expanduser()
    if raw_path.exists() or not roots.in_container():
        return str(raw_path)

    seen: set[str] = set()
    for candidate in _input_candidates(raw_path, roots):
        candidate_str = str(candidate)
        if candidate_str in seen:
            continue
        seen.add(candidate_str)
        if candidate.exists():
            logger.info(
                f"Resolved input path '{path_str}' to '{candidate_str}' "
                "for container runtime"
            )
            return candidate_str

    return str(raw_path)


def _input_candidates(raw_path: Path, roots: DataRoots) -> list[Path]:
    """Return the places a typed input path could mean, best guess first."""
    raw_string = str(raw_path)
    candidates: list[Path] = []

    # Common host path pattern: /.../data/<relative>
    marker = "/data/"
    if marker in raw_string:
        suffix = raw_string.split(marker, 1)[1]
        candidates.append(roots.data / suffix)

    if raw_path.is_absolute():
        candidates.append(roots.data / "ebooks" / raw_path.name)
        candidates.append(roots.app / raw_path.name)
    else:
        candidates.append(roots.app / raw_path)
        candidates.append(roots.data / raw_path)
        candidates.append(roots.data / "ebooks" / raw_path)

    return candidates


def _resolve_output(
    output: Optional[str],
    roots: DataRoots,
    logger: logging.Logger,
) -> Optional[str]:
    """Map a typed output path, or the default, into the mount."""
    if output is None:
        if roots.in_container():
            roots.output_root.mkdir(parents=True, exist_ok=True)
            return str(roots.output_root)
        return None

    output_path = Path(output).expanduser()
    if output_path.exists() or not roots.in_container():
        return str(output_path)

    output_string = str(output_path)
    marker = "/data/"
    if marker in output_string:
        suffix = output_string.split(marker, 1)[1]
        mapped = roots.data / suffix
        logger.info(f"Resolved output path '{output}' to '{mapped}'")
        return str(mapped)

    if not output_path.is_absolute():
        mapped = roots.output_root / output_path
        logger.info(f"Resolved relative output path '{output}' to '{mapped}'")
        return str(mapped)

    return str(output_path)
