"""OpenAI-compatible HTTP front end for GigaAM v4 (RNN-T).

Contract used by the LiteLLM gateway and by muninn:

    POST /v1/audio/transcriptions  -> {"text": "..."}
    GET  /v1/models                -> one model: gigaam-v4
    GET  /health                   -> 200 with model + load time
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from .asr import ModelError, TranscriptionEngine, engine_status
from .audio import AudioError, TooLongError, probe_duration, to_wav
from .config import MODEL_ID, load_settings

logging.basicConfig(
    level=os.environ.get("GIGAAM_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("gigaam_stt")

settings = load_settings()
engine = TranscriptionEngine(settings)
_executor = ThreadPoolExecutor(max_workers=max(1, settings.max_concurrency), thread_name_prefix="asr")
_gate = asyncio.Semaphore(max(1, settings.max_concurrency))
_started = time.time()

SUPPORTED_FORMATS = ("json", "text", "verbose_json")


def _error(status: int, message: str, err_type: str = "invalid_request_error", code: Optional[str] = None, param=None):
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": err_type, "param": param, "code": code}},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, engine.load)
    except Exception:
        log.exception("model failed to load - /health will report the failure")
    yield
    _executor.shutdown(wait=False)


app = FastAPI(
    title="gigaam-stt",
    version="1.0.0",
    description="OpenAI-compatible speech-to-text on top of GigaAM v4 (RNN-T, ru-en, MIT)",
    lifespan=lifespan,
)


@app.get("/health")
@app.get("/healthz")
async def health():
    status = engine_status(engine)
    status["uptime_s"] = round(time.time() - _started, 1)
    return JSONResponse(status_code=200 if engine.ready else 503, content=status)


@app.get("/")
async def index():
    return engine_status(engine)


@app.get("/v1/models")
async def list_models():
    created = int(engine.loaded_at.timestamp()) if engine.loaded_at else int(_started)
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": created,
                "owned_by": "salute-developers",
                "root": MODEL_ID,
                "parent": None,
            }
        ],
    }


async def _drain_upload(upload: UploadFile, dest_dir: str) -> str:
    """Stream the multipart body to disk, refusing oversized uploads (413)."""
    suffix = os.path.splitext(upload.filename or "")[1][:16]
    path = os.path.join(dest_dir, f"source{suffix}")
    written = 0
    limit = settings.max_upload_bytes
    with open(path, "wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > limit:
                raise TooLongError(
                    f"upload exceeds {settings.max_upload_mb} MB limit (GIGAAM_MAX_UPLOAD_MB)"
                )
            handle.write(chunk)
    if written == 0:
        raise AudioError("uploaded file is empty")
    log.info("received %s (%d bytes)", upload.filename or "upload", written)
    return path


@app.post("/v1/audio/transcriptions")
@app.post("/v1/audio/transcriptions/")
async def create_transcription(
    request: Request,
    file: Optional[UploadFile] = File(None),
    model: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    response_format: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    temperature: Optional[float] = Form(None),
):
    rid = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()

    if response_format not in (None, "", "json", "text", "verbose_json"):
        return _error(
            400,
            f"response_format={response_format!r} is not supported; use one of {', '.join(SUPPORTED_FORMATS)}",
            param="response_format",
        )
    if file is None or not (file.filename or "").strip():
        return _error(
            400,
            "multipart field 'file' with an audio file is required",
            param="file",
            code="missing_file",
        )
    if not engine.ready:
        return _error(503, "model is still loading", "server_error", code="model_not_ready")

    fmt = (response_format or "json").lower()
    workdir = tempfile.mkdtemp(prefix=f"gigaam-{rid}-")
    source = converted = None
    try:
        try:
            source = await _drain_upload(file, workdir)
            converted = os.path.join(workdir, "audio.wav")
            to_wav(source, converted)
            duration_s = probe_duration(converted)
        except TooLongError as exc:
            return _error(413, str(exc), "invalid_request_error", param="file")
        except AudioError as exc:
            return _error(400, str(exc), "invalid_request_error", param="file", code="bad_audio")

        if duration_s > settings.max_audio_seconds:
            return _error(
                413,
                f"audio is {duration_s:.1f}s, limit is {settings.max_audio_seconds:.0f}s (GIGAAM_MAX_AUDIO_SECONDS)",
                param="file",
            )

        loop = asyncio.get_running_loop()
        if language:
            log.info("[%s] language=%r ignored: gigaam-v4 is ru-en by itself", rid, language)
        async with _gate:
            engine.inflight += 1
            try:
                text, segments = await loop.run_in_executor(
                    _executor, engine.transcribe, converted, duration_s
                )
            finally:
                engine.inflight -= 1
    except ModelError as exc:
        engine.last_error = str(exc)
        log.error("[%s] %s", rid, exc)
        return _error(500, str(exc), "server_error", code="transcription_failed")
    except asyncio.CancelledError:
        log.warning("[%s] client disconnected", rid)
        raise
    except Exception as exc:  # keep the contract: never leak a stack trace as HTML
        log.exception("[%s] unexpected failure", rid)
        return _error(500, f"internal error: {exc}", "server_error")
    finally:
        if not settings.keep_temp:
            for path in (source, converted):
                try:
                    if path and os.path.exists(path):
                        os.unlink(path)
                except OSError:
                    pass
            try:
                os.rmdir(workdir)
            except OSError:
                pass

    wall = time.perf_counter() - t0
    rtf = wall / duration_s if duration_s > 0 else float("inf")
    log.info(
        "[%s] done audio_s=%.2f wall_s=%.2f rtf=%.3f chars=%d lang_hint=%s file=%s",
        rid, duration_s, wall, rtf, len(text), language or "-", file.filename,
    )
    headers = {"X-Process-Time": f"{wall:.3f}"}
    if fmt == "text":
        return PlainTextResponse(text, headers=headers)
    if fmt == "verbose_json":
        # LiteLLM always asks for verbose_json; OpenAI clients survive a plain
        # {"text": ...}, but the long-form pass already has real VAD boundaries.
        payload = {
            "task": "transcribe",
            "duration": round(float(duration_s), 3),
            "text": text,
            "segments": [
                {"id": index, "start": seg["start"], "end": seg["end"], "text": seg["text"]}
                for index, seg in enumerate(segments)
            ],
        }
        return JSONResponse(payload, headers=headers)
    return JSONResponse({"text": text}, headers=headers)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):  # pragma: no cover
    log.exception("unhandled error on %s %s", request.method, request.url.path)
    return _error(500, f"internal error: {exc}", "server_error")
