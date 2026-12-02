"""Shared context passed to every pipeline stage."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..config import Settings
from ..db import Database, Job
from ..errors import JobAborted, ShutdownRequested
from ..paths import JobPaths


class StopSignal:
    """Cooperative cancellation: user cancel (via DB) or worker shutdown (in-process)."""

    def __init__(self, db: Database, job_id: str, check_interval_s: float = 1.0) -> None:
        self._db = db
        self._job_id = job_id
        self._interval = check_interval_s
        self._last_check = 0.0
        self.shutdown = False

    def request_shutdown(self) -> None:
        self.shutdown = True

    def raised(self) -> Exception | None:
        if self.shutdown:
            return ShutdownRequested("worker is shutting down")
        now = time.monotonic()
        if now - self._last_check >= self._interval:
            self._last_check = now
            job = self._db.get_job(self._job_id)
            if job is None or job.status == "canceled":
                return JobAborted("job deleted")
            if job.status == "canceling":
                return JobAborted("canceled by user")
        return None


class ProgressWriter:
    """Throttled progress writes so a 10k-segment loop does not hammer SQLite."""

    def __init__(self, db: Database, job_id: str, stage: str, interval_s: float) -> None:
        self._db = db
        self._job_id = job_id
        self._stage = stage
        self._interval = interval_s
        self._last = 0.0

    def __call__(self, fraction: float, stage: str | None = None, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last < self._interval and 0.0 < fraction < 1.0:
            return
        self._last = now
        self._db.set_progress(self._job_id, stage or self._stage, fraction)


@dataclass
class JobContext:
    job: Job
    paths: JobPaths
    settings: Settings
    db: Database
    progress: ProgressWriter = field(repr=False, default=None)  # type: ignore[assignment]
    stop: StopSignal = field(repr=False, default=None)  # type: ignore[assignment]

    def check_stop(self) -> None:
        error = self.stop.raised() if self.stop else None
        if error is not None:
            raise error

    def report(self, fraction: float, stage: str | None = None, force: bool = False) -> None:
        if self.progress is not None:
            self.progress(fraction, stage=stage, force=force)

    @property
    def sample_rate(self) -> int:
        return self.settings.sample_rate
