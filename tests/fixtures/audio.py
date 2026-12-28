"""Synthetic audio payloads shared by the TTS tests."""

import io
import wave

import numpy as np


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
