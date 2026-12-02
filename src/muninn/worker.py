"""The worker: one process, one queue, jobs strictly one at a time.

Diarization is CPU-bound torch work, so parallelism here only hurts. The loop
also keeps a heartbeat in the DB so the UI can tell a dead worker from an idle one.
"""

from __future__ import annotations

import logging
import signal
import threading
from datetime import UTC, datetime

from .config import Settings, load_settings
from .db import Database, now_iso
from .errors import ShutdownRequested
from .pipeline.context import StopSignal
from .pipeline.runner import JobRunner

log = logging.getLogger("muninn.worker")

HEARTBEAT_KEY = "worker_heartbeat"


class Worker:
    def __init__(self, settings: Settings, db: Database | None = None) -> None:
        self.settings = settings
        self.db = db or Database(settings.db_path)
        self.runner = JobRunner(self.db, settings)
        self._stop = threading.Event()
        self._current: StopSignal | None = None

    # ------------------------------------------------------------- lifecycle

    def install_signal_handlers(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self._on_signal)

    def _on_signal(self, signum: int, _frame: object) -> None:
        log.info("worker received signal %d, finishing the current stage", signum)
        self.stop()

    def stop(self) -> None:
        """Ask the worker to stop; the running job goes back to the queue."""
        self._stop.set()
        if self._current is not None:
            self._current.request_shutdown()

    # ------------------------------------------------------------------- run

    def _heartbeat_loop(self) -> None:
        """Independent heartbeat: a 10-minute diarization must not look like a dead worker."""
        while not self._stop.wait(self.settings.poll_interval_s):
            self.db.set_meta(HEARTBEAT_KEY, now_iso())

    def run_once(self) -> bool:
        """Process a single queued job. Returns True when a job was taken."""
        job = self.db.claim_next_job()
        if job is None:
            return False
        stop = StopSignal(self.db, job.id, self.settings.progress_write_interval_s)
        if self._stop.is_set():
            stop.request_shutdown()
        self._current = stop
        try:
            outcome = self.runner.run(job)
        except ShutdownRequested:
            self.db.set_status(job.id, "queued")
            outcome = "queued"
        finally:
            self._current = None
        log.info("job %s finished as %s", job.id, outcome)
        return True

    def run_forever(self) -> None:
        self.db.requeue_interrupted()
        log.info("worker started, data dir %s", self.settings.data_dir)
        if self.settings.diar_backend == "fake":
            log.warning(
                "MUNINN_DIAR_BACKEND=fake: это демо-сегментатор (энергия + высота тона), а не "
                "silero+ECAPA. Метки спикеров ненастоящие, пере-кластеризация по числу спикеров "
                "невозможна (эмбеддингов нет). Для боя поставьте MUNINN_DIAR_BACKEND=auto."
            )
        threading.Thread(target=self._heartbeat_loop, daemon=True).start()
        while not self._stop.is_set():
            self.db.set_meta(HEARTBEAT_KEY, now_iso())
            try:
                worked = self.run_once()
            except Exception:
                log.exception("worker iteration failed")
                worked = False
            if not worked:
                self._stop.wait(self.settings.poll_interval_s)
        log.info("worker stopped")


def heartbeat_age(db: Database) -> float | None:
    """Seconds since the worker last touched the DB (None if it never did)."""
    raw = db.get_meta(HEARTBEAT_KEY)
    if not raw:
        return None
    try:
        when = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return (datetime.now(UTC) - when).total_seconds()


def main() -> None:
    settings = load_settings()
    worker = Worker(settings)
    worker.install_signal_handlers()
    worker.run_forever()
