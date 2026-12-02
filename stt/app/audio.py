"""Audio normalisation: every upload becomes 16 kHz mono PCM16 wav before the model."""

from __future__ import annotations

import logging
import subprocess
from typing import Tuple

import soundfile as sf

log = logging.getLogger("gigaam_stt.audio")

TARGET_SAMPLE_RATE = 16000


class AudioError(RuntimeError):
    """Input file cannot be decoded by ffmpeg."""


class TooLongError(RuntimeError):
    """Decoded audio exceeds the configured duration limit."""


def to_wav(src: str, dst: str, timeout_s: int = 1800) -> str:
    """Decode ``src`` (any container ffmpeg understands) into 16 kHz mono PCM16 wav."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        src,
        "-vn",
        "-sn",
        "-dn",
        "-map",
        "a:0",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "-y",
        dst,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        raise AudioError(f"ffmpeg timed out after {timeout_s}s") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-3:]
        raise AudioError("ffmpeg failed to decode audio: " + " | ".join(tail))
    return dst


def probe_duration(path: str) -> float:
    """Duration in seconds of a wav file produced by :func:`to_wav`."""
    try:
        info = sf.info(path)
    except Exception as exc:  # soundfile wraps libsndfile errors
        raise AudioError(f"cannot read converted audio: {exc}") from exc
    if info.samplerate <= 0 or info.frames <= 0:
        raise AudioError("converted audio is empty")
    return float(info.frames) / float(info.samplerate)


def probe_source(path: str) -> Tuple[float, str]:
    """Duration and format of the *original* upload (best effort, may raise)."""
    try:
        info = sf.info(path)
        return float(info.frames) / float(info.samplerate), str(info.format)
    except Exception:
        return 0.0, "unknown"
