"""Skip guards for the external binaries the tests shell out to.

Defined once so that every module agrees on what "ffmpeg is available"
means. The audio helpers build files with ``ffmpeg`` and read durations
through pydub, which probes the file with ``ffprobe``, so a machine with
only one of the two cannot run these tests.
"""

import shutil

import pytest

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are not both installed",
)
