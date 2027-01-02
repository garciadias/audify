"""Synthetic audio payloads shared by the TTS and assembly tests.

The builders that shell out to FFmpeg belong behind
``tests.fixtures.capabilities.needs_ffmpeg``; they are gathered here so
every test that needs "an MP3 of N seconds" or "an M4B with chapters"
produces the same file instead of a slightly different one.
"""

import io
import json
import subprocess
import wave
from pathlib import Path
from typing import Sequence, Union

import numpy as np

from audify.utils.api_config import TTSAPIConfig
from audify.utils.m4b_builder import (
    append_chapter_metadata,
    assemble_m4b,
    write_metadata_header,
)


def wav_bytes(duration_s: float = 0.3, sample_rate: int = 24000) -> bytes:
    """Valid mono 16 bit WAV bytes holding a 440 Hz sine wave."""
    n_samples = int(sample_rate * duration_s)
    t = np.linspace(0, duration_s, n_samples, endpoint=False)
    samples = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


class RecordingTTS(TTSAPIConfig):
    """A TTS provider that records what it is asked to say.

    The boundary a synthesis test patches: every batch of sentences reaches
    ``synthesize`` as the text the listener will hear, so a test asserts on
    what is spoken instead of on the synthesizer's own private methods.
    """

    def __init__(self, voice: str = "Zoey", language: str = "en"):
        super().__init__(voice=voice, language=language)
        self.texts: list[str] = []

    def synthesize(self, text: str, output_path: Path) -> bool:
        self.texts.append(text)
        Path(output_path).write_bytes(wav_bytes())
        return True

    def get_available_voices(self) -> list[str]:
        return [str(self.voice)]

    def is_available(self) -> bool:
        return True

    @property
    def provider_name(self) -> str:
        return "recording"

    @property
    def spoken(self) -> str:
        """Everything the provider was asked to say, in one string."""
        return " ".join(self.texts)


def _ffmpeg(
    source: str, seconds: float, codec: str, path: Path, container: str = ""
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            source,
            "-t",
            str(seconds),
            "-c:a",
            codec,
            *(["-f", container] if container else []),
            str(path),
        ],
        check=True,
    )
    return path


def silent_mp3(path: Union[str, Path], seconds: float) -> Path:
    """An MP3 of *seconds* of silence, for duration arithmetic."""
    return _ffmpeg("anullsrc=r=22050:cl=mono", seconds, "libmp3lame", Path(path))


def tone_mp3(path: Union[str, Path], seconds: float) -> Path:
    """An MP3 of *seconds* of 440 Hz tone, for assertions about bit rate.

    Silence compresses to almost nothing whatever bit rate is asked for, so
    a test that reads the density of the finished audio back needs real
    sound in it.
    """
    return _ffmpeg("sine=f=440", seconds, "libmp3lame", Path(path))


def aac_track(
    path: Union[str, Path], seconds: float = 1.0, tone: bool = False
) -> Path:
    """An untagged AAC track in an MP4 container, as the synthesizer leaves it.

    Set *tone* for an audible 440 Hz sine instead of silence, which ffprobe
    reports with a slightly more realistic bit rate.
    """
    source = "sine=f=440" if tone else "anullsrc=r=22050:cl=mono"
    return _ffmpeg(source, seconds, "aac", Path(path), container="mp4")


def make_m4b(
    path: Union[str, Path], chapters: Sequence[tuple[str, float]]
) -> Path:
    """An untagged M4B carrying *chapters*, as runs before Library items made.

    Each chapter is a ``(title, seconds)`` pair; the track is one continuous
    tone as long as every chapter together.
    """
    path = Path(path)
    raw = aac_track(
        path.with_suffix(".raw.m4a"), sum(d for _, d in chapters), tone=True
    )
    metadata = path.with_suffix(".txt")
    write_metadata_header(metadata, {})
    start_ms = 0
    for title, duration in chapters:
        start_ms = append_chapter_metadata(metadata, title, start_ms, duration)
    assemble_m4b(raw, metadata, path)
    raw.unlink(missing_ok=True)
    metadata.unlink(missing_ok=True)
    return path


def bit_rate(path: Union[str, Path]) -> int:
    """The bit rate ffprobe reads back from a finished audio file.

    How dense the audio is can only be judged from the file itself: the
    encoder is asked for a target and answers with what it managed.
    """
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=bit_rate",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(probe.stdout.strip())


def m4b_tags(path: Union[str, Path]) -> dict:
    """The container tags ffprobe reads back from an M4B.

    Assertions about what a Part carries (its title and its ``track``) have
    to read the finished file, because the tags are written by FFmpeg from
    the metadata file rather than by the caller.
    """
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(probe.stdout)["format"].get("tags", {})
