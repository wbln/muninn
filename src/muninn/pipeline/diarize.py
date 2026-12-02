"""Local diarization: silero VAD + ECAPA embeddings + agglomerative clustering.

torch/speechbrain are imported lazily inside the functions: the web process and
the test suite must import this module without the heavy stack installed.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Settings
from ..errors import PipelineError
from . import audio, cluster
from .context import JobContext

log = logging.getLogger("muninn.diarize")

BACKEND_REAL = "silero-ecapa"

Embedding = tuple[list[list[float] | None], list[dict[str, Any]]]


def _torch(settings: Settings):
    import torch

    torch.set_num_threads(max(1, settings.torch_threads))
    return torch


def speech_segments(wav_float: np.ndarray, settings: Settings) -> list[tuple[float, float]]:
    """VAD over the whole recording, seconds."""
    torch = _torch(settings)
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:  # pragma: no cover - depends on the [diar] extra
        raise PipelineError(f"silero-vad is not installed: {exc}") from exc

    vad = load_silero_vad()
    # silero's STFT is float32-only: a float64 array fails deep inside the model
    samples = torch.from_numpy(np.ascontiguousarray(wav_float, dtype=np.float32))
    timestamps = get_speech_timestamps(
        samples,
        vad,
        sampling_rate=settings.sample_rate,
        threshold=settings.vad_threshold,
        min_speech_duration_ms=settings.vad_min_speech_ms,
        min_silence_duration_ms=settings.vad_min_silence_ms,
        max_speech_duration_s=settings.vad_max_speech_s,
        return_seconds=True,
    )
    return [(float(t["start"]), float(t["end"])) for t in timestamps]


def _load_model(settings: Settings):
    from speechbrain.inference.speaker import EncoderClassifier

    savedir = settings.models_dir / "ecapa"
    if savedir.exists() and not os.access(savedir, os.R_OK | os.X_OK):
        raise PipelineError(
            f"speaker weights in {savedir} are not readable by uid {os.getuid()}"
            " (in Docker the image must chown the weights to the service user)"
        )

    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(settings.models_dir / "ecapa"),
        run_opts={"device": "cpu"},
    )


def compute_embeddings(
    boundaries: Sequence[tuple[float, float]],
    audio_float: np.ndarray,
    settings: Settings,
    npz_path: Path,
    progress: Any = None,
) -> Embedding:
    """One ECAPA embedding per segment >= embed_min_s; shorter segments get None.

    Embeddings are cached in ``embs.npz`` before any clustering experiment:
    recomputing them costs minutes on 2 CPU and thresholds get retuned a lot.
    """
    meta = [
        {"start": round(s, 3), "end": round(e, 3), "dur": round(e - s, 3)} for (s, e) in boundaries
    ]
    wanted = [m["dur"] >= settings.embed_min_s for m in meta]

    cached = _read_cache(npz_path, meta, wanted)
    if cached is not None:
        log.info("reusing cached embeddings from %s", npz_path.name)
        return cached

    torch = _torch(settings)
    model = _load_model(settings)
    embeddings: list[list[float] | None] = []
    total = len(meta)
    for index, item in enumerate(meta):
        if not wanted[index]:
            embeddings.append(None)
            continue
        start = int(item["start"] * settings.sample_rate)
        end = int(item["end"] * settings.sample_rate)
        chunk = audio_float[start:end]
        with torch.no_grad():
            vector = model.encode_batch(torch.from_numpy(chunk)).squeeze().numpy()
        norm = float(np.linalg.norm(vector)) or 1.0
        embeddings.append((vector / norm).astype(np.float32).tolist())
        if progress is not None:
            progress((index + 1) / total)
    _write_cache(npz_path, embeddings, meta, wanted)
    return embeddings, meta


def _read_cache(npz_path: Path, meta: list[dict[str, Any]], wanted: list[bool]) -> Embedding | None:
    if not npz_path.exists():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            stored_meta = json.loads(str(data["meta_json"]))
            embeddings = data["embs"]
            has_emb = data["has_emb"].astype(bool)
    except Exception:
        log.warning("ignoring unreadable embedding cache %s", npz_path)
        return None
    if stored_meta != meta or list(has_emb) != wanted:
        log.info("embedding cache is stale (segments changed)")
        return None
    result: list[list[float] | None] = []
    iterator = iter(embeddings)
    for flag in has_emb:
        result.append(next(iterator).tolist() if flag else None)
    return result, stored_meta


def _write_cache(
    npz_path: Path,
    embeddings: list[list[float] | None],
    meta: list[dict[str, Any]],
    wanted: list[bool],
) -> None:
    compact = np.array([e for e in embeddings if e is not None], dtype=np.float32)
    np.savez_compressed(
        npz_path,
        embs=compact,
        meta_json=json.dumps(meta),
        has_emb=np.array(wanted, dtype=bool),
    )


def speaker_stats(
    labels: Sequence[int],
    meta: Sequence[dict[str, Any]],
    audio_float: np.ndarray,
    settings: Settings,
) -> list[dict[str, Any]]:
    """Minutes of speech, segment count, median F0 and a gender guess per speaker."""
    numbers = sorted(set(labels))
    stats: list[dict[str, Any]] = []
    for number in numbers:
        index = [i for i, label in enumerate(labels) if label == number]
        segments = [(meta[i]["start"], meta[i]["end"]) for i in index]
        minutes = sum(meta[i]["dur"] for i in index) / 60.0
        f0 = cluster.speaker_f0(audio_float, settings.sample_rate, segments)
        gender = None if f0 is None else ("F" if f0 > settings.f0_female_hz else "M")
        stats.append(
            {
                "number": int(number),
                "segments": len(index),
                "minutes": round(minutes, 3),
                "f0": None if f0 is None else round(f0, 1),
                "gender": gender,
            }
        )
    return stats


def _real_stack_available() -> bool:
    return (
        importlib.util.find_spec("silero_vad") is not None
        and importlib.util.find_spec("speechbrain") is not None
    )


def diarize(ctx: JobContext) -> dict[str, Any]:
    """Full local diarization of ``01_mono.wav``; writes ``segments.json``.

    ``MUNINN_DIAR_BACKEND`` picks the engine: ``real`` (silero + ECAPA, missing
    dependencies are an error), ``fake`` (energy + pitch, for demos and self-checks
    on synthetic audio) or ``auto`` — real when the torch stack is importable.

    When the job asks for a different number of speakers (``jobs.recluster``) the
    saved embeddings are re-cut instead: seconds instead of minutes, and the STT
    stage afterwards reuses every chunk text it already has.
    """
    requested = ctx.job.n_speakers if ctx.job.recluster else None
    if requested is not None or ctx.job.recluster:
        try:
            return recluster_from_embeddings(ctx, requested)
        except PipelineError as exc:
            log.warning("re-clustering is not possible (%s) — running full diarization", exc)

    wav_float = audio.pcm_to_float(audio.read_pcm(ctx.paths.mono))
    ctx.report(0.0, force=True)

    backend = ctx.settings.diar_backend
    if backend not in ("auto", "real", "fake"):
        raise PipelineError(f"unknown MUNINN_DIAR_BACKEND {backend!r}")
    use_fake = backend == "fake" or (backend == "auto" and not _real_stack_available())
    if use_fake:
        if backend != "fake":
            log.warning("torch/silero are not importable — falling back to the fake diarizer")
        from .fake_diar import fake_diarize

        if requested is not None:
            log.warning(
                "the demo diarizer cannot honour n_speakers=%s — it has no embeddings", requested
            )
        return fake_diarize(ctx, wav_float)
    return _real_diarize(ctx, wav_float, requested)


def _real_diarize(
    ctx: JobContext, wav_float: np.ndarray, requested: int | None = None
) -> dict[str, Any]:
    """silero VAD + ECAPA embeddings + agglomerative clustering."""
    settings = ctx.settings
    boundaries = speech_segments(wav_float, settings)
    if not boundaries:
        raise PipelineError("VAD found no speech in the recording")
    log.info(
        "VAD: %d speech segments, %.0f s of speech",
        len(boundaries),
        sum(e - s for s, e in boundaries),
    )

    embeddings, meta = compute_embeddings(
        boundaries,
        wav_float,
        settings,
        ctx.paths.embeddings,
        progress=lambda frac: ctx.report(0.1 + 0.6 * frac),
    )
    ctx.check_stop()

    embedded_index = [i for i, emb in enumerate(embeddings) if emb is not None]
    if not embedded_index:
        raise PipelineError(
            f"no segment is long enough for an embedding (>= {settings.embed_min_s}s)"
        )
    matrix = np.array([embeddings[i] for i in embedded_index], dtype=np.float32)
    linkage_matrix = cluster.build_linkage(matrix)
    sweep_rows = log_sweep(linkage_matrix)
    embedded_labels, mode, requested_out = labels_from_linkage(
        linkage_matrix, matrix, meta, embedded_index, settings, requested
    )
    labels = _assign_all(meta, embedded_index, embedded_labels)
    ctx.report(0.9, force=True)

    return write_segments(
        ctx,
        build_payload(
            labels,
            meta,
            wav_float,
            settings,
            sweep_rows,
            mode=mode,
            requested=requested_out,
        ),
    )


def labels_from_linkage(
    linkage_matrix: np.ndarray,
    matrix: np.ndarray,
    meta: Sequence[dict[str, Any]],
    embedded_index: Sequence[int],
    settings: Settings,
    requested: int | None,
) -> tuple[Sequence[int], str, int | None]:
    """Cluster labels of the embedded segments: threshold (auto) or exactly k (manual).

    Shared by the full diarization and the re-cluster path so that "the owner says
    there were three people" means the same thing in both.
    """
    durations = [meta[i]["dur"] for i in embedded_index]
    if requested is None:
        raw = cluster.cut(linkage_matrix, settings.diar_threshold)
        folded = cluster.fold_small_clusters(matrix, raw, settings.cluster_min_size)
        return cluster.renumber_by_speech(folded, durations), "auto", None
    if requested > len(embedded_index):
        raise PipelineError(
            f"cannot split {len(embedded_index)} voiced segments into {requested} speakers"
        )
    return (
        cluster.renumber_by_speech(cluster.cut_to_n(matrix, requested), durations),
        "manual",
        requested,
    )


def log_sweep(linkage_matrix: np.ndarray) -> list[cluster.SweepRow]:
    """Run the threshold sweep and log cluster sizes — this is what a human reads."""
    sweep_rows = cluster.sweep(linkage_matrix)
    for row in sweep_rows:
        log.info(
            "t=%.2f: %d clusters, >=5 segs: %s", row.threshold, row.n_clusters, row.big_clusters
        )
    return sweep_rows


def build_payload(
    labels: Sequence[int],
    meta: Sequence[dict[str, Any]],
    wav_float: np.ndarray,
    settings: Settings,
    sweep_rows: Sequence[cluster.SweepRow],
    *,
    mode: str,
    requested: int | None = None,
    backend: str = BACKEND_REAL,
) -> dict[str, Any]:
    """The ``segments.json`` document, shared by the full and the re-cluster path."""
    return {
        "backend": backend,
        "mode": mode,
        "threshold": None if mode == "manual" else settings.diar_threshold,
        "requested_n_speakers": requested,
        "n_speakers": len(set(labels)),
        "sweep": [row.as_dict() for row in sweep_rows],
        "speakers": speaker_stats(labels, meta, wav_float, settings),
        "segments": [dict(m, speaker=int(label)) for m, label in zip(meta, labels, strict=True)],
    }


def write_segments(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    ctx.paths.segments.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return payload


# ------------------------------------------------------- re-clustering (fast)


def load_embeddings(npz_path: Path) -> tuple[np.ndarray, list[dict[str, Any]], list[bool]] | None:
    """``embs.npz`` -> (matrix of embedded segments, meta of all segments, has_emb flags)."""
    if not npz_path.exists():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            matrix = data["embs"]
            has_emb = data["has_emb"].astype(bool)
    except Exception:
        log.warning("ignoring unreadable embedding cache %s", npz_path)
        return None
    if matrix.ndim != 2 or len(has_emb) != len(meta):
        log.warning("ignoring malformed embedding cache %s", npz_path)
        return None
    return matrix, meta, list(has_emb)


def recluster_from_embeddings(ctx: JobContext, n_speakers: int | None) -> dict[str, Any]:
    """Relabel the recording from ``embs.npz`` only — no VAD, no ECAPA, no STT.

    ``n_speakers=None`` re-applies the automatic threshold; a number cuts the
    already built linkage tree at exactly that many clusters.
    """
    settings = ctx.settings
    loaded = load_embeddings(ctx.paths.embeddings)
    if loaded is None:
        raise PipelineError(
            f"{ctx.paths.embeddings.name} is missing — the job was diarized without real "
            "speaker embeddings (MUNINN_DIAR_BACKEND=fake?)"
        )
    matrix, meta, has_emb = loaded
    embedded_index = [i for i, flag in enumerate(has_emb) if flag]
    if not embedded_index or len(matrix) != len(embedded_index):
        raise PipelineError(f"{ctx.paths.embeddings.name} holds no usable embeddings")

    wav_float = audio.pcm_to_float(audio.read_pcm(ctx.paths.mono))
    linkage_matrix = cluster.build_linkage(matrix)
    embedded_labels, mode, requested = labels_from_linkage(
        linkage_matrix, matrix, meta, embedded_index, settings, n_speakers
    )
    labels = _assign_all(meta, embedded_index, embedded_labels)
    ctx.report(0.9, force=True)
    payload = build_payload(
        labels, meta, wav_float, settings, log_sweep(linkage_matrix), mode=mode, requested=requested
    )
    log.info(
        "re-clustered from %s: %d speakers (%s)",
        ctx.paths.embeddings.name,
        payload["n_speakers"],
        mode,
    )
    return write_segments(ctx, payload)


def _assign_all(
    meta: Sequence[dict[str, Any]], embedded_index: Sequence[int], embedded_labels: Sequence[int]
) -> list[int]:
    """Scatter per-embedding labels back onto every VAD segment."""
    labels = [0] * len(meta)
    for position, index in enumerate(embedded_index):
        labels[index] = int(embedded_labels[position])
    return cluster.borrow_labels([(m["start"], m["end"]) for m in meta], embedded_index, labels)
