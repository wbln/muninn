"""SQLite storage: job queue, per-stage bookkeeping, speaker names.

One writer at a time is assumed (single worker process); WAL + busy_timeout make
the web process tolerate the worker's writes. Connections are short-lived: the
web process is multi-threaded and the worker is a separate process.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from . import stages as st
from .errors import ConfigError
from .paths import JobPaths

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    title       TEXT NOT NULL,
    description TEXT,
    status      TEXT NOT NULL,
    stage       TEXT,
    progress    REAL NOT NULL DEFAULT 0,
    error       TEXT,
    stages      TEXT NOT NULL DEFAULT '{}',
    duration_s  REAL,
    n_speakers  INTEGER,
    recluster   INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    started_at  TEXT,
    finished_at TEXT,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_status_idx ON jobs (status, created_at);

CREATE TABLE IF NOT EXISTS speakers (
    job_id   TEXT NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    number   INTEGER NOT NULL,
    name     TEXT,
    segments INTEGER NOT NULL DEFAULT 0,
    minutes  REAL NOT NULL DEFAULT 0,
    f0       REAL,
    gender   TEXT,
    PRIMARY KEY (job_id, number)
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    username   TEXT NOT NULL UNIQUE,
    pass_hash  TEXT NOT NULL,
    is_admin   INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash   TEXT PRIMARY KEY,
    user_id      INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    created_at   TEXT NOT NULL,
    expires_at   TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_expiry_idx ON sessions (expires_at);
"""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def iso_minus(seconds: float) -> str:
    return (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat(timespec="seconds")


def iso_plus(seconds: float) -> str:
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def default_stages() -> dict[str, dict[str, Any]]:
    return {name: {"status": st.PENDING, "attempts": 0} for name in st.STAGES}


@dataclass
class User:
    id: int
    username: str
    is_admin: bool
    created_at: str
    # хеш лежит рядом, но в as_dict не попадает — API не должен его показать
    pass_hash: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"username": self.username, "is_admin": self.is_admin}


@dataclass
class Job:
    id: str
    filename: str
    title: str
    status: str
    stage: str | None
    progress: float
    error: str | None
    stages: dict[str, dict[str, Any]]
    duration_s: float | None
    created_at: str
    started_at: str | None
    finished_at: str | None
    n_speakers: int | None = None
    recluster: bool = False
    description: str | None = None
    owner_id: int | None = None
    owner_name: str | None = None

    def stage_status(self, name: str) -> str:
        return self.stages.get(name, {}).get("status", st.PENDING)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "title": self.title,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 4),
            "error": self.error,
            "stages": self.stages,
            "duration_s": self.duration_s,
            "n_speakers": self.n_speakers,
            "description": self.description,
            "owner": self.owner_name,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


@dataclass
class Speaker:
    number: int
    name: str | None
    segments: int
    minutes: float
    f0: float | None
    gender: str | None

    def label(self) -> str:
        return self.name or f"Спикер {self.number}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "number": self.number,
            "name": self.name,
            "label": self.label(),
            "segments": self.segments,
            "minutes": round(self.minutes, 2),
            "f0": None if self.f0 is None else round(self.f0, 1),
            "gender": self.gender,
        }


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.jobs_root = path.parent / "jobs"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            probe = self.path.parent / ".write-probe"
            probe.touch()
            probe.unlink()
        except OSError as exc:
            raise ConfigError(
                f"data directory {self.path.parent} is not writable ({exc}); "
                "for Docker bind mounts run `chown -R 10001:10001 ./data`"
            ) from exc
        self.init_schema()

    @contextmanager
    def cursor(self) -> Any:
        conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.cursor() as conn:
            conn.executescript(SCHEMA)
            known = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
            for column, ddl in (
                ("n_speakers", "INTEGER"),
                ("recluster", "INTEGER NOT NULL DEFAULT 0"),
                ("description", "TEXT"),
                ("owner_id", "INTEGER REFERENCES users (id)"),
            ):
                if column not in known:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {column} {ddl}")

    # ------------------------------------------------------------------ jobs

    def create_job(
        self,
        *,
        filename: str,
        title: str,
        suffix: str,
        description: str | None = None,
        owner_id: int | None = None,
    ) -> Job:
        job_id = new_id()
        ts = now_iso()
        paths = JobPaths(self.jobs_root, job_id)
        paths.ensure()
        (paths.dir / ".source_ext").write_text(suffix, encoding="utf-8")
        with self.cursor() as conn:
            conn.execute(
                "INSERT INTO jobs (id, filename, title, description, status, stages,"
                " created_at, updated_at, owner_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    filename,
                    title,
                    description,
                    st.JOB_QUEUED,
                    json.dumps(default_stages()),
                    ts,
                    ts,
                    owner_id,
                ),
            )
        job = self.get_job(job_id)
        assert job is not None
        return job

    def get_job(self, job_id: str) -> Job | None:
        with self.cursor() as conn:
            row = conn.execute(
                "SELECT j.*, u.username AS owner_name FROM jobs j"
                " LEFT JOIN users u ON u.id = j.owner_id WHERE j.id = ?",
                (job_id,),
            ).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 200, owner_id: int | None = None) -> list[Job]:
        """owner_id=None — все задачи (вид администратора), иначе только этого владельца."""
        sql = (
            "SELECT j.*, u.username AS owner_name FROM jobs j"
            " LEFT JOIN users u ON u.id = j.owner_id"
        )
        args: tuple[Any, ...] = (limit,)
        if owner_id is not None:
            sql += " WHERE j.owner_id = ?"
            args = (owner_id, limit)
        with self.cursor() as conn:
            rows = conn.execute(
                sql + " ORDER BY j.created_at DESC, j.rowid DESC LIMIT ?", args
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def claim_next_job(self) -> Job | None:
        """Atomically move the oldest queued job to running."""
        with self.cursor() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT id FROM jobs WHERE status = ? ORDER BY created_at, rowid LIMIT 1",
                    (st.JOB_QUEUED,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None
                job_id = row["id"]
                ts = now_iso()
                conn.execute(
                    "UPDATE jobs SET status = ?, started_at = COALESCE(started_at, ?),"
                    " error = NULL, updated_at = ? WHERE id = ?",
                    (st.JOB_RUNNING, ts, ts, job_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return self.get_job(job_id)

    def requeue_interrupted(self) -> int:
        """Startup recovery: a job left 'running' by a crash goes back to the queue."""
        with self.cursor() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status = ?, updated_at = ? WHERE status = ?",
                (st.JOB_QUEUED, now_iso(), st.JOB_RUNNING),
            )
        return cur.rowcount

    def set_status(self, job_id: str, status: str, error: str | None = None) -> None:
        ts = now_iso()
        finished = ts if status in st.TERMINAL_STATUSES else None
        with self.cursor() as conn:
            conn.execute(
                "UPDATE jobs SET status = ?, error = ?, finished_at = COALESCE(?, finished_at),"
                " updated_at = ? WHERE id = ?",
                (status, error, finished, ts, job_id),
            )

    def set_progress(self, job_id: str, stage: str, progress: float) -> None:
        with self.cursor() as conn:
            conn.execute(
                "UPDATE jobs SET stage = ?, progress = ?, updated_at = ? WHERE id = ?",
                (stage, max(0.0, min(1.0, progress)), now_iso(), job_id),
            )

    def set_stage(self, job_id: str, stage: str, status: str, error: str | None = None) -> None:
        job = self.get_job(job_id)
        if job is None:
            return
        info = dict(job.stages.get(stage, {"attempts": 0}))
        if status == st.RUNNING:
            info["attempts"] = int(info.get("attempts", 0)) + 1
            info["started_at"] = now_iso()
        if status in (st.DONE, st.FAILED):
            info["finished_at"] = now_iso()
        info["status"] = status
        info["error"] = error
        job.stages[stage] = info
        with self.cursor() as conn:
            conn.execute(
                "UPDATE jobs SET stages = ?, updated_at = ? WHERE id = ?",
                (json.dumps(job.stages, ensure_ascii=False), now_iso(), job_id),
            )

    def reset_stages(self, job_id: str, from_stage: str) -> list[str]:
        """Mark from_stage and everything downstream as pending and requeue the job."""
        targets = list(st.from_stage(from_stage))
        job = self.get_job(job_id)
        if job is None:
            return []
        for name in targets:
            info = dict(job.stages.get(name, {}))
            info["status"] = st.PENDING
            info["error"] = None
            job.stages[name] = info
        with self.cursor() as conn:
            conn.execute(
                "UPDATE jobs SET stages = ?, status = ?, stage = ?, progress = 0, error = NULL,"
                " finished_at = NULL, updated_at = ? WHERE id = ?",
                (
                    json.dumps(job.stages, ensure_ascii=False),
                    st.JOB_QUEUED,
                    from_stage,
                    now_iso(),
                    job_id,
                ),
            )
        return targets

    def set_speaker_count(self, job_id: str, n_speakers: int | None) -> None:
        """Remember how many speakers the user wants and ask the worker to re-cut the clusters."""
        with self.cursor() as conn:
            conn.execute(
                "UPDATE jobs SET n_speakers = ?, recluster = 1, updated_at = ? WHERE id = ?",
                (n_speakers, now_iso(), job_id),
            )

    def clear_recluster(self, job_id: str) -> None:
        with self.cursor() as conn:
            conn.execute("UPDATE jobs SET recluster = 0 WHERE id = ?", (job_id,))

    def set_duration(self, job_id: str, duration_s: float) -> None:
        with self.cursor() as conn:
            conn.execute(
                "UPDATE jobs SET duration_s = ?, updated_at = ? WHERE id = ?",
                (round(duration_s, 2), now_iso(), job_id),
            )

    def set_title(self, job_id: str, title: str) -> None:
        with self.cursor() as conn:
            conn.execute(
                "UPDATE jobs SET title = ?, updated_at = ? WHERE id = ?",
                (title, now_iso(), job_id),
            )

    def set_description(self, job_id: str, description: str | None) -> None:
        with self.cursor() as conn:
            conn.execute(
                "UPDATE jobs SET description = ?, updated_at = ? WHERE id = ?",
                (description, now_iso(), job_id),
            )

    def delete_job(self, job_id: str) -> None:
        with self.cursor() as conn:
            conn.execute("DELETE FROM speakers WHERE job_id = ?", (job_id,))
            conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    # -------------------------------------------------------------- speakers

    def get_speakers(self, job_id: str) -> list[Speaker]:
        with self.cursor() as conn:
            rows = conn.execute(
                "SELECT * FROM speakers WHERE job_id = ? ORDER BY number", (job_id,)
            ).fetchall()
        return [
            Speaker(
                number=r["number"],
                name=r["name"],
                segments=r["segments"],
                minutes=r["minutes"],
                f0=r["f0"],
                gender=r["gender"],
            )
            for r in rows
        ]

    def names_by_number(self, job_id: str) -> dict[int, str]:
        return {s.number: s.label() for s in self.get_speakers(job_id)}

    def upsert_speaker_stats(self, job_id: str, stats: list[dict[str, Any]]) -> None:
        """Store diarization stats, keeping names the user already assigned."""
        with self.cursor() as conn:
            existing = {
                r["number"]: r["name"]
                for r in conn.execute(
                    "SELECT number, name FROM speakers WHERE job_id = ?", (job_id,)
                ).fetchall()
            }
            conn.execute("DELETE FROM speakers WHERE job_id = ?", (job_id,))
            for item in stats:
                number = int(item["number"])
                conn.execute(
                    "INSERT INTO speakers (job_id, number, name, segments, minutes, f0, gender)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        job_id,
                        number,
                        existing.get(number),
                        int(item.get("segments", 0)),
                        float(item.get("minutes", 0.0)),
                        item.get("f0"),
                        item.get("gender"),
                    ),
                )

    def set_speaker_names(self, job_id: str, names: dict[int, str | None]) -> None:
        with self.cursor() as conn:
            for number, name in names.items():
                clean = (name or "").strip() or None
                conn.execute(
                    "UPDATE speakers SET name = ? WHERE job_id = ? AND number = ?",
                    (clean, job_id, int(number)),
                )

    # ----------------------------------------------------------- users, sessions

    def create_user(self, username: str, pass_hash: str, is_admin: bool = False) -> User:
        """IntegrityError (имя занято) поднимает как ValueError — вызывающий решает."""
        try:
            with self.cursor() as conn:
                cur = conn.execute(
                    "INSERT INTO users (username, pass_hash, is_admin, created_at)"
                    " VALUES (?, ?, ?, ?)",
                    (username, pass_hash, 1 if is_admin else 0, now_iso()),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"пользователь {username!r} уже существует") from exc
        user = self.get_user(cur.lastrowid)
        assert user is not None
        return user

    def get_user(self, user_id: int) -> User | None:
        with self.cursor() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self._row_to_user(row) if row else None

    def get_user_by_name(self, username: str) -> User | None:
        with self.cursor() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        return self._row_to_user(row) if row else None

    def list_users(self) -> list[User]:
        with self.cursor() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY id").fetchall()
        return [self._row_to_user(r) for r in rows]

    def user_count(self) -> int:
        with self.cursor() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def set_password(self, user_id: int, pass_hash: str) -> None:
        """Смена пароля аннулирует все сессии пользователя — старый токен умирает."""
        with self.cursor() as conn:
            conn.execute("UPDATE users SET pass_hash = ? WHERE id = ?", (pass_hash, user_id))
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))

    def claim_orphan_jobs(self, user_id: int) -> int:
        """Забирает задачи без владельца (наследие до авторизации) первому админу."""
        with self.cursor() as conn:
            cur = conn.execute(
                "UPDATE jobs SET owner_id = ?, updated_at = ? WHERE owner_id IS NULL",
                (user_id, now_iso()),
            )
        return cur.rowcount

    def create_session(self, token_hash: str, user_id: int, ttl_days: int = 14) -> None:
        ts = now_iso()
        with self.cursor() as conn:
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at, last_seen_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (token_hash, user_id, ts, iso_plus(ttl_days * 86400), ts),
            )

    def get_session_user(self, token_hash: str) -> User | None:
        with self.cursor() as conn:
            row = conn.execute(
                "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id"
                " WHERE s.token_hash = ? AND s.expires_at > ?",
                (token_hash, now_iso()),
            ).fetchone()
        return self._row_to_user(row) if row else None

    def touch_session(self, token_hash: str, min_interval_s: float = 60.0) -> None:
        """Скользящий срок: last_seen и expires обновляются не чаще раза в минуту."""
        with self.cursor() as conn:
            conn.execute(
                "UPDATE sessions SET last_seen_at = ?, expires_at = ?"
                " WHERE token_hash = ? AND last_seen_at <= ?",
                (now_iso(), iso_plus(14 * 86400), token_hash, iso_minus(min_interval_s)),
            )

    def revoke_session(self, token_hash: str) -> None:
        with self.cursor() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    def purge_expired_sessions(self) -> int:
        with self.cursor() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now_iso(),))
        return cur.rowcount

    # ------------------------------------------------------------------ meta

    def set_meta(self, key: str, value: str) -> None:
        with self.cursor() as conn:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def get_meta(self, key: str) -> str | None:
        with self.cursor() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def delete_meta(self, key: str) -> None:
        with self.cursor() as conn:
            conn.execute("DELETE FROM meta WHERE key = ?", (key,))

    # UI-overrides of the env models; keys "stt_model"/"summary_model".
    # Empty value means "back to the env default".

    def get_setting(self, key: str) -> str | None:
        value = self.get_meta(key)
        return value or None

    def set_setting(self, key: str, value: str | None) -> None:
        if value:
            self.set_meta(key, value)
        else:
            self.delete_meta(key)

    # ---------------------------------------------------------------- helper

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> User:
        return User(
            id=int(row["id"]),
            username=row["username"],
            is_admin=bool(row["is_admin"]),
            created_at=row["created_at"],
            pass_hash=row["pass_hash"],
        )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Job:
        try:
            stages_map = json.loads(row["stages"] or "{}")
        except json.JSONDecodeError:
            stages_map = default_stages()
        keys = row.keys()
        return Job(
            id=row["id"],
            filename=row["filename"],
            title=row["title"],
            status=row["status"],
            stage=row["stage"],
            progress=float(row["progress"] or 0.0),
            error=row["error"],
            stages=stages_map,
            duration_s=row["duration_s"],
            n_speakers=row["n_speakers"],
            recluster=bool(row["recluster"]),
            description=row["description"],
            owner_id=row["owner_id"] if "owner_id" in keys else None,
            owner_name=row["owner_name"] if "owner_name" in keys else None,
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )
