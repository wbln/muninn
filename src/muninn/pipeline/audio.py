"""Audio I/O: ffmpeg decode + plain ``wave`` reading.

torchaudio is deliberately never used for I/O: the CPU wheel frequently ends up
mismatched with the CUDA one speechbrain drags in, and the ``wave`` module has
no such problem (see README, "Pitfalls").
"""

from __future__ import annotations

import array
import subprocess
import wave
from io import BytesIO
from pathlib import Path

import numpy as np

from ..errors import PipelineError

FFMPEG_TIMEOUT_S = 3600


def _run(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=FFMPEG_TIMEOUT_S)
    except FileNotFoundError as exc:  # pragma: no cover - image always has ffmpeg
        raise PipelineError(f"{cmd[0]} is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        raise PipelineError(f"{cmd[0]} timed out after {FFMPEG_TIMEOUT_S}s") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
        raise PipelineError(f"{cmd[0]} failed (exit {proc.returncode}): {' / '.join(tail)}")
    return proc.stdout


def to_mono(src: Path, dst: Path, sample_rate: int) -> None:
    """Decode any input container to mono 16-bit PCM wav."""
    _run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-map",
            "a:0",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
    )


def probe_duration(path: Path) -> float | None:
    """Recording length in seconds; None when the container does not tell us."""
    try:
        out = _run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ]
        )
    except PipelineError:
        return None
    try:
        return float(out.strip())
    except ValueError:
        return None


def read_pcm(path: Path) -> np.ndarray:
    """Read a mono 16-bit wav into an int16 array."""
    with wave.open(str(path), "rb") as wav:
        channels, width = wav.getnchannels(), wav.getsampwidth()
        if channels != 1:
            raise PipelineError(f"{path.name}: expected mono audio, got {channels} channels")
        if width != 2:
            raise PipelineError(f"{path.name}: expected 16-bit audio, got {width * 8}-bit")
        frames = wav.readframes(wav.getnframes())
    data = array.array("h")
    data.frombytes(frames)
    return np.frombuffer(data, dtype=np.int16, count=len(data)).copy()


def pcm_to_float(pcm: np.ndarray) -> np.ndarray:
    """int16 -> float32 in [-1, 1], the shape both silero and ECAPA want."""
    return pcm.astype(np.float32) / 32768.0


def wav_bytes(pcm: np.ndarray, sample_rate: int) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


def write_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    path.write_bytes(wav_bytes(pcm, sample_rate))


def slice_pcm(pcm: np.ndarray, sample_rate: int, start: float, end: float) -> np.ndarray:
    a = max(0, int(start * sample_rate))
    b = min(len(pcm), int(end * sample_rate))
    return pcm[a : max(a, b)]
