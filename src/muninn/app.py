"""FastAPI application: upload, job list, job page, speaker names, artifacts.

The API is the only writer of job state besides the worker; the worker owns the
pipeline. Nothing here talks to a model directly.

Authorization: session cookie + double-submit CSRF (see auth.py). Everything
under /api/ requires a session except /api/health and /api/login; pages
redirect to /login without one. Jobs belong to the user who uploaded them —
foreign job ids answer 404, not 403, so the API never confirms existence.
"""

from __future__ import annotations

import json
import logging
import secrets
import shutil
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import auth
from . import stages as st
from .config import Settings, load_settings
from .db import Database, Job, User
from .paths import ARTIFACT_NAMES, JobPaths, safe_filename
from .pipeline import render
from .pipeline.gateway import GatewayClient
from .worker import heartbeat_age

log = logging.getLogger("muninn.api")

ALLOWED_SUFFIXES = frozenset(
    {".wav", ".mp3", ".m4a", ".mp4", ".mov", ".ogg", ".opus", ".flac", ".aac", ".webm"}
)
UPLOAD_CHUNK = 1024 * 1024
STATIC_DIR = Path(__file__).parent / "static"

SESSION_COOKIE = "muninn_session"
CSRF_COOKIE = "muninn_csrf"
PUBLIC_API_PATHS = frozenset({"/api/health", "/api/login"})
WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
LOGIN_ERROR = "неверное имя или пароль"
AUTH_REQUIRED = "необходима авторизация"
CSRF_FAILED = "нужен токен CSRF (заголовок X-CSRF-Token)"
ADMIN_ONLY = "только для администратора"


class SpeakerNameIn(BaseModel):
    number: int
    name: str | None = None


class SpeakersIn(BaseModel):
    speakers: list[SpeakerNameIn] = Field(default_factory=list)


class SpeakerCountIn(BaseModel):
    """null — вернуться на автоматический порог; число — ровно столько спикеров."""

    n_speakers: int | None = Field(default=None, ge=1, le=16)


class RetryIn(BaseModel):
    stage: str | None = None


class TitleIn(BaseModel):
    title: str


class JobEditIn(BaseModel):
    """title и description необязательны, но хотя бы одно поле прийти должно."""

    title: str | None = None
    description: str | None = None


class SettingsIn(BaseModel):
    """null — сброс override'а обратно на дефолт из env."""

    stt_model: str | None = None
    summary_model: str | None = None


class LoginIn(BaseModel):
    username: str
    password: str


MAX_DESCRIPTION_CHARS = 500
MAX_MODEL_NAME_CHARS = 100


def _read_text(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.exists() else None


def _stage_view(job: Job) -> list[dict[str, Any]]:
    out = []
    for name in st.STAGES:
        info = dict(job.stages.get(name, {"status": st.PENDING}))
        out.append(
            {
                "name": name,
                **{
                    key: info.get(key)
                    for key in ("status", "attempts", "error", "started_at", "finished_at")
                },
            }
        )
    return out


def create_app(settings: Settings | None = None, db: Database | None = None) -> FastAPI:
    settings = settings or load_settings()
    db = db or Database(settings.db_path)
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="muninn", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.settings = settings
    app.state.db = db
    app.state.gateway_cache = (0.0, [])
    app.state.login_limiter = auth.LoginLimiter()
    # фальшивый хеш для «пользователя, которого нет»: ответ при неверном имени
    # тратит то же время, что и при неверном пароле (нет oracle по таймингу)
    app.state.dummy_hash = auth.hash_password(secrets.token_hex(16))
    db.purge_expired_sessions()

    # ------------------------------------------------------------------ auth

    def _session_user(request: Request) -> User | None:
        token = request.cookies.get(SESSION_COOKIE)
        if not token:
            return None
        token_hash = auth.hash_token(token)
        user = db.get_session_user(token_hash)
        if user is not None:
            db.touch_session(token_hash)
        return user

    def _cookie_secure(request: Request) -> bool:
        flag = settings.cookie_secure
        if flag in ("1", "true", "yes", "on"):
            return True
        if flag in ("0", "false", "no", "off"):
            return False
        # auto: X-Forwarded-Proto спуфится любым клиентом, пока за ним нет
        # доверенного края — учитываем его только от сокета из trusted_proxies
        if not auth.peer_is_trusted(request, settings.trusted_proxies):
            return False
        return request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower() == "https"

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/"):
            if path in PUBLIC_API_PATHS:
                return await call_next(request)
            user = _session_user(request)
            if user is None:
                return JSONResponse({"detail": AUTH_REQUIRED}, status_code=401)
            if request.method in WRITE_METHODS and not auth.csrf_matches(
                request.cookies.get(CSRF_COOKIE, ""), request.headers.get("x-csrf-token", "")
            ):
                return JSONResponse({"detail": CSRF_FAILED}, status_code=403)
            request.state.user = user
            token = auth.set_current_user(user)
            try:
                return await call_next(request)
            finally:
                auth.reset_current_user(token)
        if path == "/login" or path.startswith("/static"):
            return await call_next(request)
        user = _session_user(request)
        if user is None:
            return RedirectResponse("/login", status_code=302)
        request.state.user = user
        token = auth.set_current_user(user)
        try:
            return await call_next(request)
        finally:
            auth.reset_current_user(token)

    @app.get("/login", include_in_schema=False)
    def login_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "login.html")

    @app.post("/api/login")
    def login(payload: LoginIn, request: Request) -> JSONResponse:
        ip = auth.client_ip(request, settings.trusted_proxies)
        remaining = app.state.login_limiter.locked_for(ip, payload.username)
        if remaining > 0:
            minutes = int(remaining // 60) + 1
            return JSONResponse(
                {"detail": f"слишком много попыток, попробуй через {minutes} мин"},
                status_code=429,
                headers={"Retry-After": str(int(remaining) + 1)},
            )
        user = db.get_user_by_name(payload.username)
        if user is None:
            auth.verify_password(payload.password, app.state.dummy_hash)  # выравниваем тайминг
            ok = False
        else:
            ok = auth.verify_password(payload.password, user.pass_hash)
        if not ok:
            app.state.login_limiter.failure(ip, payload.username)
            log.info("login failed for %r from %s", payload.username, ip)
            return JSONResponse({"detail": LOGIN_ERROR}, status_code=401)
        app.state.login_limiter.reset(ip, payload.username)
        session_token = auth.new_session_token()
        db.create_session(auth.hash_token(session_token), user.id, auth.SESSION_TTL_DAYS)
        secure = _cookie_secure(request)
        log.info("login ok for %r from %s", user.username, ip)
        response = JSONResponse(user.as_dict())
        response.set_cookie(
            SESSION_COOKIE,
            session_token,
            max_age=auth.SESSION_TTL_DAYS * 86400,
            httponly=True,
            samesite="lax",
            secure=secure,
            path="/",
        )
        # double-submit CSRF: читается JS'ом, сверяется с заголовком на записи
        response.set_cookie(
            CSRF_COOKIE,
            auth.new_csrf_token(),
            max_age=auth.SESSION_TTL_DAYS * 86400,
            samesite="lax",
            secure=secure,
            path="/",
        )
        return response

    @app.post("/api/logout")
    def logout(request: Request) -> JSONResponse:
        token = request.cookies.get(SESSION_COOKIE)
        if token:
            db.revoke_session(auth.hash_token(token))
        response = JSONResponse({"status": "ok"})
        response.delete_cookie(SESSION_COOKIE, path="/")
        response.delete_cookie(CSRF_COOKIE, path="/")
        return response

    @app.get("/api/me")
    def me() -> dict[str, Any]:
        return _require_user().as_dict()

    # ------------------------------------------------------------------ pages

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/job/{job_id}", include_in_schema=False)
    def job_page(job_id: str) -> FileResponse:
        _require_job(db, job_id, _require_user())
        return FileResponse(STATIC_DIR / "job.html")

    # ----------------------------------------------------------------- status

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        """What the UI needs to know before letting a user wait for a job."""
        age = heartbeat_age(db)
        models = _gateway_models(app.state, settings)
        stt_model = db.get_setting("stt_model") or settings.stt_model
        summary_model = db.get_setting("summary_model") or settings.summary_model
        return {
            "worker_alive": age is not None and age <= max(5.0, settings.poll_interval_s * 5),
            "worker_heartbeat_age_s": None if age is None else round(age, 1),
            "gateway_configured": bool(settings.litellm_url and settings.litellm_api_key),
            "gateway_reachable": models is not None,
            "gateway_models": models or [],
            "stt_model": stt_model,
            "stt_available": models is not None and stt_model in models,
            "summary_model": summary_model,
            "summary_available": models is not None and summary_model in models,
            "max_upload_mb": settings.max_upload_mb,
        }

    # --------------------------------------------------------------- settings

    def _settings_view() -> dict[str, Any]:
        models = _gateway_models(app.state, settings)
        return {
            "stt_model": db.get_setting("stt_model") or settings.stt_model,
            "summary_model": db.get_setting("summary_model") or settings.summary_model,
            "stt_default": settings.stt_model,
            "summary_default": settings.summary_model,
            "gateway_reachable": models is not None,
            # an unreachable gateway yields an empty list; saved values stay visible
            "gateway_models": models or [],
        }

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        _require_admin()
        return _settings_view()

    @app.put("/api/settings")
    def put_settings(payload: SettingsIn) -> dict[str, Any]:
        """Model overrides live in the DB (meta) and survive container rebuilds;
        null clears an override and falls back to the env default."""
        _require_admin()
        provided = payload.model_fields_set
        for key in ("stt_model", "summary_model"):
            if key not in provided:
                continue
            value = getattr(payload, key)
            value = (value or "").strip() or None
            if value and len(value) > MAX_MODEL_NAME_CHARS:
                raise HTTPException(422, f"{key} is longer than {MAX_MODEL_NAME_CHARS} characters")
            db.set_setting(key, value)
        log.info(
            "settings updated: %s", {k: db.get_setting(k) for k in ("stt_model", "summary_model")}
        )
        return _settings_view()

    # ------------------------------------------------------------------- jobs

    @app.get("/api/jobs")
    def list_jobs(limit: int = 200) -> dict[str, Any]:
        user = _require_user()
        # свои задачи; админ видит все — у каждой поле owner, UI рисует бейдж «чужая»
        owner_id = None if user.is_admin else user.id
        return {"jobs": [job.as_dict() for job in db.list_jobs(limit=limit, owner_id=owner_id)]}

    @app.post("/api/jobs", status_code=201)
    async def create_job(file: UploadFile = File(...), description: str = Form("")) -> JSONResponse:
        user = _require_user()
        clean_description: str | None = (description or "").strip() or None
        if clean_description and len(clean_description) > MAX_DESCRIPTION_CHARS:
            raise HTTPException(
                400, f"description is longer than {MAX_DESCRIPTION_CHARS} characters"
            )
        original = file.filename or "upload"
        suffix = Path(original).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(
                415,
                f"unsupported file type {suffix or original!r}; "
                f"allowed: {', '.join(sorted(ALLOWED_SUFFIXES))}",
            )
        name = safe_filename(original)
        job = db.create_job(
            filename=name,
            title=Path(name).stem or name,
            suffix=suffix,
            description=clean_description,
            owner_id=user.id,
        )
        paths = JobPaths(settings.jobs_dir, job.id)
        target = paths.source_for(suffix)
        written = 0
        try:
            with target.open("wb") as handle:
                while chunk := await file.read(UPLOAD_CHUNK):
                    written += len(chunk)
                    if written > settings.max_upload_bytes:
                        raise HTTPException(
                            413,
                            f"file is larger than MUNINN_MAX_UPLOAD_MB={settings.max_upload_mb}",
                        )
                    handle.write(chunk)
        except BaseException:
            # never leave a half-written upload behind: the job would fail in decode anyway
            shutil.rmtree(paths.dir, ignore_errors=True)
            db.delete_job(job.id)
            raise
        finally:
            await file.close()
        if written == 0:
            shutil.rmtree(paths.dir, ignore_errors=True)
            db.delete_job(job.id)
            raise HTTPException(400, "uploaded file is empty")
        log.info("job %s created from %s (%d bytes)", job.id, name, written)
        return JSONResponse(_job_view(job, paths, db), status_code=201)

    @app.get("/api/jobs/{job_id}")
    def job_detail(job_id: str) -> dict[str, Any]:
        job = _require_job(db, job_id, _require_user())
        return _job_view(job, JobPaths(settings.jobs_dir, job_id), db)

    @app.patch("/api/jobs/{job_id}")
    def patch_job(job_id: str, payload: TitleIn) -> dict[str, Any]:
        job = _require_job(db, job_id, _require_user())
        title = payload.title.strip()
        if not title:
            raise HTTPException(422, "title must not be empty")
        db.set_title(job_id, title[:200])
        if job.stage_status("render") == st.DONE:
            db.reset_stages(job_id, "render")
        return _job_view(db.get_job(job_id) or job, JobPaths(settings.jobs_dir, job_id), db)

    @app.put("/api/jobs/{job_id}")
    def edit_job(job_id: str, payload: JobEditIn) -> dict[str, Any]:
        """Edit title and/or description; idempotent — a PUT that changes nothing
        requeues nothing. A description edit requeues ONLY summarize (render does
        not use it); a title edit requeues from render, which covers summarize."""
        job = _require_job(db, job_id, _require_user())
        if payload.title is None and payload.description is None:
            raise HTTPException(422, "provide title and/or description")
        title: str | None = None
        if payload.title is not None:
            title = payload.title.strip()
            if not title:
                raise HTTPException(422, "title must not be empty")
            title = title[:200]
        description: str | None = None
        if payload.description is not None:
            description = payload.description.strip() or None
            if description and len(description) > MAX_DESCRIPTION_CHARS:
                raise HTTPException(
                    422, f"description is longer than {MAX_DESCRIPTION_CHARS} characters"
                )
        title_changed = title is not None and title != job.title
        desc_changed = payload.description is not None and description != job.description
        if title_changed and title is not None:
            db.set_title(job_id, title)
        if desc_changed:
            db.set_description(job_id, description)
        requeued: list[str] = []
        if title_changed and job.stage_status("render") == st.DONE:
            requeued = db.reset_stages(job_id, "render")
        elif desc_changed and job.stage_status("summarize") == st.DONE:
            requeued = db.reset_stages(job_id, "summarize")
        return {
            **_job_view(db.get_job(job_id) or job, JobPaths(settings.jobs_dir, job_id), db),
            "requeued_stages": requeued,
        }

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, str]:
        job = _require_job(db, job_id, _require_user())
        if job.status in (st.JOB_RUNNING, st.JOB_CANCELING):
            raise HTTPException(409, "job is running; cancel it first")
        db.delete_job(job_id)
        shutil.rmtree(JobPaths(settings.jobs_dir, job_id).dir, ignore_errors=True)
        return {"status": "deleted", "id": job_id}

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str, payload: RetryIn | None = None) -> dict[str, Any]:
        job = _require_job(db, job_id, _require_user())
        if job.status == st.JOB_RUNNING:
            raise HTTPException(409, "job is running")
        requested = (payload.stage if payload else None) or _first_incomplete(job)
        if requested not in st.STAGES:
            raise HTTPException(400, f"unknown stage {requested!r}; known: {', '.join(st.STAGES)}")
        reset = db.reset_stages(job_id, requested)
        log.info("job %s requeued from stage %s", job_id, requested)
        return {
            "job": (db.get_job(job_id) or job).as_dict(),
            "requeued_stages": reset,
        }

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        job = _require_job(db, job_id, _require_user())
        if job.status == st.JOB_QUEUED:
            db.set_status(job_id, st.JOB_CANCELED, "canceled before it started")
        elif job.status == st.JOB_RUNNING:
            db.set_status(job_id, st.JOB_CANCELING)
        else:
            raise HTTPException(409, f"job is {job.status}, nothing to cancel")
        return {"job": (db.get_job(job_id) or job).as_dict()}

    @app.put("/api/jobs/{job_id}/speakers")
    def set_speakers(job_id: str, payload: SpeakersIn) -> dict[str, Any]:
        """Rename speakers; transcript and summary are regenerated with the names.

        Idempotent: the client sends every name in one batch, and a PUT that
        changes nothing (double click, retry while the re-render is already
        running) queues no second pass — one rename means exactly one
        render+summarize requeue.
        """
        job = _require_job(db, job_id, _require_user())
        speakers = db.get_speakers(job_id)
        known = {speaker.number for speaker in speakers}
        names = {item.number: item.name for item in payload.speakers}
        unknown = sorted(set(names) - known)
        if unknown:
            raise HTTPException(422, f"unknown speaker numbers: {unknown}")
        stored = {speaker.number: speaker.name for speaker in speakers}
        cleaned = {number: ((name or "").strip() or None) for number, name in names.items()}
        changed = any(cleaned[number] != stored.get(number) for number in cleaned)
        db.set_speaker_names(job_id, names)
        requeued: list[str] = []
        if changed and JobPaths(settings.jobs_dir, job_id).transcript_json.exists():
            requeued = db.reset_stages(job_id, "render")
        return {
            "job": (db.get_job(job_id) or job).as_dict(),
            "speakers": [s.as_dict() for s in db.get_speakers(job_id)],
            "requeued_stages": requeued,
        }

    @app.put("/api/jobs/{job_id}/speakers/count")
    def set_speaker_count(job_id: str, payload: SpeakerCountIn) -> dict[str, Any]:
        """Change the number of speakers by re-cutting the saved clusters.

        No VAD, no ECAPA, no STT: the embeddings and the chunk texts are already on
        disk, so this is a seconds-long relabel plus render/summarize.
        """
        job = _require_job(db, job_id, _require_user())
        if job.status in (st.JOB_RUNNING, st.JOB_CANCELING):
            raise HTTPException(409, "job is running; wait for it or cancel it first")
        paths = JobPaths(settings.jobs_dir, job_id)
        voiced = _voiced_segments(paths)
        if voiced is None:
            raise HTTPException(409, "the job is not diarized yet — nothing to re-cluster")
        requested = payload.n_speakers
        if requested is not None and requested > voiced:
            raise HTTPException(
                422,
                f"only {voiced} voiced segments in this recording, cannot split into {requested}",
            )
        db.set_speaker_count(job_id, requested)
        requeued = db.reset_stages(job_id, "diarize")
        log.info("job %s: speaker count -> %s", job_id, requested if requested else "auto")
        return {
            "job": (db.get_job(job_id) or job).as_dict(),
            "n_speakers": requested,
            "max_speakers": voiced,
            "requeued_stages": requeued,
        }

    @app.get("/api/jobs/{job_id}/file/{name}")
    def job_file(job_id: str, name: str) -> FileResponse:
        _require_job(db, job_id, _require_user())
        if name not in ARTIFACT_NAMES:
            raise HTTPException(404, "unknown artifact")
        path = JobPaths(settings.jobs_dir, job_id).dir / name
        if not path.exists():
            raise HTTPException(404, f"{name} is not produced yet")
        return FileResponse(path, filename=f"{job_id}-{name}")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


# ------------------------------------------------------------------- helpers


def _require_user() -> User:
    """Кого middleware признал владельцем запроса; без сессии сюда не доходят."""
    user = auth.current_user()
    if user is None:  # pragma: no cover - middleware не пускает без сессии
        raise HTTPException(401, AUTH_REQUIRED)
    return user


def _require_admin() -> User:
    user = _require_user()
    if not user.is_admin:
        raise HTTPException(403, ADMIN_ONLY)
    return user


def _require_job(db: Database, job_id: str, user: User) -> Job:
    """Чужая задача отвечает 404, а не 403: API не подтверждает её существование."""
    job = db.get_job(job_id)
    if job is None or (job.owner_id != user.id and not user.is_admin):
        raise HTTPException(404, "job not found")
    return job


def _voiced_segments(paths: JobPaths) -> int | None:
    """How many voiced segments the diarization produced (None = not diarized)."""
    if not paths.segments.exists():
        return None
    try:
        segments = json.loads(paths.segments.read_text(encoding="utf-8")).get("segments", [])
    except json.JSONDecodeError:
        return None
    return len(segments)


def _first_incomplete(job: Job) -> str:
    for name in st.STAGES:
        if job.stage_status(name) != st.DONE:
            return name
    return st.STAGES[0]


def _job_view(job: Job, paths: JobPaths, db: Database) -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    if paths.transcript_json.exists():
        chunks = json.loads(paths.transcript_json.read_text(encoding="utf-8"))["chunks"]
        turns = render.decorate(render.merge_turns(chunks), db.names_by_number(job.id))
    return {
        "job": job.as_dict(),
        "stages": _stage_view(job),
        "max_speakers": _voiced_segments(paths),
        "speakers": [s.as_dict() for s in db.get_speakers(job.id)],
        "turns": turns,
        "transcript_md": _read_text(paths.transcript_md),
        "summary_md": _read_text(paths.summary_md),
        "artifacts": [name for name in ARTIFACT_NAMES if (paths.dir / name).exists()],
    }


def _gateway_models(
    state: Any, settings: Settings, ttl_s: float = 30.0, fail_ttl_s: float = 5.0
) -> list[str] | None:
    """Cached /v1/models probe — the UI polls status every couple of seconds.

    None means the probe failed; failures are retried sooner than successes.
    """
    cached_at, models = getattr(state, "gateway_cache", (0.0, None))
    if not settings.litellm_url or not settings.litellm_api_key:
        return None
    if time.monotonic() - cached_at < (ttl_s if models is not None else fail_ttl_s):
        return models
    models = GatewayClient(settings).models()
    state.gateway_cache = (time.monotonic(), models)
    return models
