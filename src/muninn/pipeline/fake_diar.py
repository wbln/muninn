"""Cheap diarizer used for demos and self-checks (``MUNINN_DIAR_BACKEND=fake``).

silero does not treat synthesized tones as speech, so a synthetic wav cannot be
pushed through the real backend. This module fills the same contract — energy
segmentation plus a median split on pitch — so a deployment can be verified end to
end without a real recording and without the torch stack. It is not a speaker
model: never trust its labels on real audio.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np

from ..config import Settings
from ..errors import PipelineError
from . import cluster
from .context import JobContext
from .diarize import speaker_stats

log = logging.getLogger("muninn.fake_diar")

FRAME_S = 0.05
MIN_SEGMENT_S = 0.35
MERGE_GAP_S = 0.3


def energy_segments(wav_float: np.ndarray, settings: Settings) -> list[tuple[float, float]]:
    """RMS-envelope segmentation: speech is whatever is louder than 15 % of p95."""
    sample_rate = settings.sample_rate
    frame = max(1, int(FRAME_S * sample_rate))
    usable = (len(wav_float) // frame) * frame
    if usable == 0:
        return []
    rms = np.sqrt((wav_float[:usable].reshape(-1, frame) ** 2).mean(axis=1))
    floor = 0.15 * float(np.percentile(rms, 95))
    voiced = rms > max(floor, 1e-4)

    segments: list[list[float]] = []
    for index, flag in enumerate(voiced):
        if not flag:
            continue
        start = index * FRAME_S
        if segments and start - segments[-1][1] <= MERGE_GAP_S:
            segments[-1][1] = start + FRAME_S
        else:
            segments.append([start, start + FRAME_S])
    return [(start, end) for start, end in segments if end - start >= MIN_SEGMENT_S]


def split_by_pitch(
    boundaries: list[tuple[float, float]], wav_float: np.ndarray, settings: Settings
) -> tuple[list[int], list[float]]:
    """Median split on F0: two groups, the one speaking more becomes speaker 1."""
    pitches = [
        cluster.estimate_f0(
            wav_float[int(start * settings.sample_rate) : int(end * settings.sample_rate)],
            settings.sample_rate,
        )
        for start, end in boundaries
    ]
    measured = [value for value in pitches if value is not None]
    if not measured:
        raise PipelineError("fake diarizer could not measure pitch in any segment")
    median = float(np.median(measured))

    durations = [end - start for start, end in boundaries]
    low_speech = sum(
        d for d, f0 in zip(durations, pitches, strict=True) if f0 is None or f0 <= median
    )
    high_speech = sum(durations) - low_speech
    low_label, high_label = (1, 2) if low_speech >= high_speech else (2, 1)
    labels = [low_label if (f0 is None or f0 <= median) else high_label for f0 in pitches]
    return labels, durations


def fake_diarize(ctx: JobContext, wav_float: np.ndarray) -> dict[str, Any]:
    """Same contract and same artifact as :func:`muninn.pipeline.diarize.diarize`."""
    settings = ctx.settings
    boundaries = energy_segments(wav_float, settings)
    if not boundaries:
        raise PipelineError("fake diarizer found no speech in the recording")
    ctx.report(0.3, force=True)

    labels, _durations = split_by_pitch(boundaries, wav_float, settings)
    meta = [
        {"start": round(start, 3), "end": round(end, 3), "dur": round(end - start, 3)}
        for start, end in boundaries
    ]
    ctx.report(0.9, force=True)

    payload = {
        "threshold": None,
        "backend": "fake",
        "mode": "auto",
        "requested_n_speakers": None,
        "n_speakers": len(set(labels)),
        "sweep": [],
        "speakers": speaker_stats(labels, meta, wav_float, settings),
        "segments": [dict(m, speaker=int(label)) for m, label in zip(meta, labels, strict=True)],
    }
    ctx.paths.segments.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log.info("fake diarizer: %d segments, %d speakers", len(meta), payload["n_speakers"])
    return payload
