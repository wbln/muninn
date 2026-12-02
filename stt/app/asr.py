"""GigaAM v4 (RNN-T, dual head) wrapper: model loading and batch transcription.

The heavy imports (torch, gigaam) happen inside :meth:`TranscriptionEngine.load`
so that thread-related environment variables are already in place when torch
initialises its OpenMP pools.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional

from .config import MODEL_ID, Settings

log = logging.getLogger("gigaam_stt.asr")


class ModelError(RuntimeError):
    """The ASR model could not be loaded or used."""


class TranscriptionEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = None
        self.torch = None
        self.vad_model_path: Optional[str] = None
        self.loaded_at: Optional[datetime] = None
        self.load_seconds: Optional[float] = None
        self.last_error: Optional[str] = None
        self.inflight = 0

    # ------------------------------------------------------------------ load
    @property
    def ready(self) -> bool:
        return self.model is not None

    def _configure_threads(self) -> int:
        threads = max(1, int(self.settings.threads))
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(threads))
        return threads

    def load(self) -> None:
        settings = self.settings
        threads = self._configure_threads()
        t0 = time.perf_counter()
        log.info(
            "loading %s (revision=%s, head=%s) from %s on cpu with %d thread(s)",
            MODEL_ID, settings.model_name, settings.head, settings.model_dir, threads,
        )
        try:
            import torch  # noqa: WPS433 (late import on purpose)
            import gigaam  # noqa: WPS433
        except ImportError as exc:  # pragma: no cover
            raise ModelError(f"torch/gigaam are not importable: {exc}") from exc

        self.torch = torch
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except (RuntimeError, ValueError):  # already initialised
            pass

        if not os.path.isdir(settings.model_dir):
            raise ModelError(f"model dir {settings.model_dir} does not exist (build did not download weights?)")

        try:
            self.model = gigaam.load_model(
                settings.model_name,
                device="cpu",
                download_root=settings.model_dir,
                fp16_encoder=False,
                use_flash=False,
            )
        except Exception as exc:
            raise ModelError(f"cannot load {settings.model_name}: {exc}") from exc

        self.vad_model_path = self._warm_vad(gigaam, torch)
        self.load_seconds = round(time.perf_counter() - t0, 2)
        self.loaded_at = datetime.now(timezone.utc)
        if settings.warmup:
            self._warmup()
        self.load_seconds = round(time.perf_counter() - t0, 2)
        log.info("model %s ready in %.2fs (vad=%s)", MODEL_ID, self.load_seconds, self.vad_model_path)

    def _warm_vad(self, gigaam_module, torch) -> Optional[str]:
        """Prime the VAD exactly the way transcribe_longform will use it.

        ``get_vad_model`` is lru_cached and defaults to ``~/.cache/gigaam``; we
        point it at the checkpoint baked into the image instead, and fall back
        to the library default if that path is not accepted.
        """
        candidate = os.path.join(self.settings.model_dir, "vad.ckpt")
        from gigaam.vad_utils import get_vad_model

        device = torch.device("cpu")
        if os.path.isfile(candidate):
            try:
                get_vad_model(device, model_path=candidate)
                log.info("VAD loaded from %s", candidate)
                return candidate
            except Exception as exc:
                log.warning("cannot load VAD from %s (%s); falling back to default cache", candidate, exc)
        try:
            get_vad_model(device)
            log.info("VAD loaded from the library default cache")
        except Exception as exc:
            # Long-form input will fail later, but short files still work.
            log.error("VAD unavailable, long-form transcription may fail: %s", exc)
        return None

    def _warmup(self) -> None:
        """Run both inference paths once so the first real request is not slow."""
        import tempfile

        import numpy as np
        import soundfile as sf

        sr = 16000
        with tempfile.TemporaryDirectory() as tmp:
            short = os.path.join(tmp, "warm_short.wav")
            long_ = os.path.join(tmp, "warm_long.wav")
            sf.write(short, np.zeros(sr // 2, dtype="float32"), sr)
            sf.write(long_, np.zeros(sr * 4, dtype="float32"), sr)
            t0 = time.perf_counter()
            self.transcribe(short, 0.5)
            self.transcribe(long_, 4.0)
            log.info("warmup finished in %.2fs", time.perf_counter() - t0)

    # ----------------------------------------------------------- transcription
    def transcribe(self, wav_path: str, duration_s: float):
        """Transcribe a 16 kHz mono wav; long files go through the native VAD path.

        Returns ``(text, segments)`` where segments is a list of
        ``{"start": float, "end": float, "text": str}`` — real boundaries for the
        long-form pass, one whole-file segment for a short file.
        """
        if self.model is None:
            raise ModelError("model is not loaded")
        settings = self.settings
        t0 = time.perf_counter()
        try:
            if duration_s <= settings.short_limit_s:
                result = self.model.transcribe(wav_path)
                text = " ".join(self._head_text(result).split()).strip()
                segments = [{"start": 0.0, "end": round(float(duration_s), 3), "text": text}]
            else:
                kwargs: dict = dict(
                    fr_batch_size=settings.fr_batch_size,
                    vad_batch_size=settings.vad_batch_size,
                )
                if self.vad_model_path:
                    kwargs["vad_model_path"] = self.vad_model_path
                result = self.model.transcribe_longform(wav_path, **kwargs)
                segments = self._head_segments(result)
                text = " ".join(seg["text"] for seg in segments).strip()
        except Exception as exc:
            raise ModelError(f"transcription failed: {exc}") from exc
        log.debug("inference %.2fs for %.2fs of audio", time.perf_counter() - t0, duration_s)
        return text, segments

    def _head_text(self, result) -> str:
        item = result.get(self.settings.head) if isinstance(result, dict) else result
        if item is None:
            available = ", ".join(result) if isinstance(result, dict) else type(result).__name__
            raise ModelError(f"head {self.settings.head!r} missing from result ({available})")
        return getattr(item, "text", str(item))

    def _head_segments(self, result) -> list:
        """Long-form result -> [{"start", "end", "text"}] with real VAD boundaries."""
        item = result.get(self.settings.head) if isinstance(result, dict) else result
        if item is None:
            available = ", ".join(result) if isinstance(result, dict) else type(result).__name__
            raise ModelError(f"head {self.settings.head!r} missing from result ({available})")
        segments = getattr(item, "segments", None)
        if not segments:
            return [{"start": 0.0, "end": 0.0, "text": (getattr(item, "text", "") or "").strip()}]
        out = []
        for seg in segments:
            text = " ".join((getattr(seg, "text", "") or "").split())
            if not text:
                continue
            try:
                start, end = float(getattr(seg, "start", 0.0)), float(getattr(seg, "end", 0.0))
            except (TypeError, ValueError):
                start, end = 0.0, 0.0
            out.append({"start": round(start, 3), "end": round(end, 3), "text": text})
        return out


def engine_status(engine: TranscriptionEngine) -> dict:
    settings = engine.settings
    now = datetime.now(timezone.utc)
    return {
        "status": "ok" if engine.ready else "loading",
        "model": MODEL_ID,
        "model_revision": settings.model_name,
        "head": settings.head,
        "device": "cpu",
        "threads": settings.threads,
        "loaded": engine.ready,
        "loaded_at": engine.loaded_at.isoformat(timespec="seconds") if engine.loaded_at else None,
        "load_seconds": engine.load_seconds,
        "uptime_s": round((now - engine.loaded_at).total_seconds(), 1) if engine.loaded_at else None,
        "inflight": engine.inflight,
        "last_error": engine.last_error,
    }
