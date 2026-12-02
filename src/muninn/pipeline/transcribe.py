"""STT stage: merge VAD segments into chunks, send them to the gateway, checkpoint."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..errors import PipelineError
from . import audio
from .context import JobContext
from .gateway import GatewayClient

log = logging.getLogger("muninn.transcribe")

CHECKPOINT_EVERY = 5


def merge_segments(
    segments: list[dict[str, Any]], gap_s: float, max_chunk_s: float
) -> list[dict[str, Any]]:
    """Glue adjacent segments of the same speaker: STT likes sentences, not fragments."""
    chunks: list[dict[str, Any]] = []
    for segment in segments:
        last = chunks[-1] if chunks else None
        if (
            last is not None
            and last["speaker"] == segment["speaker"]
            and segment["start"] - last["end"] <= gap_s
            and segment["end"] - last["start"] <= max_chunk_s
        ):
            last["end"] = segment["end"]
        else:
            chunks.append(
                {
                    "start": segment["start"],
                    "end": segment["end"],
                    "speaker": segment["speaker"],
                    "text": None,
                }
            )
    return chunks


def _read_chunks(path: Path) -> list[dict[str, Any]]:
    """Chunks of the previous transcribe run, [] when there is none."""
    if not path.exists():
        return []
    try:
        chunks = json.loads(path.read_text(encoding="utf-8")).get("chunks", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    return [chunk for chunk in chunks if isinstance(chunk, dict)]


def _span(chunk: dict[str, Any]) -> tuple[float, float]:
    return (round(float(chunk["start"]), 3), round(float(chunk["end"]), 3))


def texts_by_span(chunks: list[dict[str, Any]]) -> dict[tuple[float, float], str]:
    """Transcribed text keyed by the audio span — the text depends on the audio only."""
    return {
        _span(chunk): chunk["text"]
        for chunk in chunks
        if isinstance(chunk.get("text"), str) and "start" in chunk and "end" in chunk
    }


def apply_texts(chunks: list[dict[str, Any]], texts: dict[tuple[float, float], str]) -> int:
    """Fill in text for chunks that were already transcribed; returns how many."""
    reused = 0
    for chunk in chunks:
        text = texts.get(_span(chunk))
        if text is not None:
            chunk["text"] = text
            reused += 1
    return reused


def relabel_existing(
    previous: list[dict[str, Any]], segments: list[dict[str, Any]]
) -> list[dict[str, Any]] | None:
    """Keep the chunk boundaries STT already saw and move only the speaker label.

    Re-clustering changes labels, not the audio, so reusing the old spans leaves the
    transcribe stage with nothing to send to STT. A chunk gets the speaker that owns
    most of its speech. Returns None when the old chunks no longer tile the current
    segments — then the diarization really changed and the caller re-plans.
    """
    if not previous or not segments:
        return None
    chunks: list[dict[str, Any]] = []
    position = 0
    for old in previous:
        if "start" not in old or "end" not in old:
            return None
        start, end = float(old["start"]), float(old["end"])
        taken: list[dict[str, Any]] = []
        while position < len(segments) and float(segments[position]["start"]) < end - 1e-3:
            taken.append(segments[position])
            position += 1
        if not taken:
            return None
        if (
            abs(float(taken[0]["start"]) - start) > 1e-3
            or abs(float(taken[-1]["end"]) - end) > 1e-3
        ):
            return None
        speech: dict[int, float] = {}
        for segment in taken:
            speaker = int(segment["speaker"])
            speech[speaker] = speech.get(speaker, 0.0) + float(segment["dur"])
        chunks.append(
            {
                "start": start,
                "end": end,
                "speaker": min(speech, key=lambda number: (-speech[number], number)),
                "text": old.get("text") if isinstance(old.get("text"), str) else None,
            }
        )
    if position != len(segments):
        return None
    return chunks


def _save(path: Path, chunks: list[dict[str, Any]]) -> None:
    path.write_text(
        json.dumps({"version": 1, "chunks": chunks}, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def transcribe(ctx: JobContext, client: GatewayClient | None = None) -> list[dict[str, Any]]:
    """transcribe stage: segments.json -> transcript.json (list of chunks with text)."""
    if not ctx.paths.segments.exists():
        raise PipelineError("segments.json is missing — run the diarize stage first")
    segments = json.loads(ctx.paths.segments.read_text(encoding="utf-8"))["segments"]
    settings = ctx.settings

    previous = _read_chunks(ctx.paths.transcript_json)
    chunks = relabel_existing(previous, segments)
    if chunks is None:
        chunks = merge_segments(segments, settings.merge_gap_s, settings.max_chunk_s)
    reused = apply_texts(chunks, texts_by_span(previous))
    if not chunks:
        raise PipelineError("no chunks to transcribe")
    log.info(
        "%d segments -> %d chunks (%d already transcribed)", len(segments), len(chunks), reused
    )

    client = client or GatewayClient(settings)
    pcm = audio.read_pcm(ctx.paths.mono)
    total = len(chunks)
    for index, chunk in enumerate(chunks):
        if chunk["text"] is not None:
            continue
        ctx.check_stop()
        ctx.report(0.05 + 0.95 * index / total)
        clip = audio.slice_pcm(pcm, settings.sample_rate, chunk["start"], chunk["end"])
        if clip.size == 0:
            chunk["text"] = ""
            continue
        chunk["text"] = client.transcribe(clip, settings.sample_rate)
        if (index + 1) % CHECKPOINT_EVERY == 0:
            _save(ctx.paths.transcript_json, chunks)
    _save(ctx.paths.transcript_json, chunks)
    ctx.report(1.0, force=True)
    return chunks
