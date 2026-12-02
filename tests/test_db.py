"""SQLite layer: queue semantics, stage bookkeeping, speaker names."""

from __future__ import annotations

from pathlib import Path

import pytest

from muninn import stages as st
from muninn.db import Database, default_stages
from muninn.errors import ConfigError
from muninn.paths import JobPaths


@pytest.fixture
def database(tmp_path: Path) -> Database:
    return Database(tmp_path / "muninn.db")


def test_create_job_makes_a_directory_and_pending_stages(
    database: Database, tmp_path: Path
) -> None:
    job = database.create_job(filename="a.wav", title="A", suffix=".wav")
    assert job.status == st.JOB_QUEUED
    assert job.stages == default_stages()
    job_dir = tmp_path / "jobs" / job.id
    assert job_dir.is_dir()
    assert (job_dir / ".source_ext").read_text() == ".wav"
    assert JobPaths(tmp_path / "jobs", job.id).source.suffix == ".wav"


def test_claim_is_fifo_and_single_winner(database: Database) -> None:
    first = database.create_job(filename="1.wav", title="1", suffix=".wav")
    second = database.create_job(filename="2.wav", title="2", suffix=".wav")
    assert database.claim_next_job().id == first.id
    assert database.claim_next_job().id == second.id
    assert database.claim_next_job() is None


def test_requeue_interrupted_recovers_from_a_crash(database: Database) -> None:
    job = database.create_job(filename="a.wav", title="A", suffix=".wav")
    database.claim_next_job()
    assert database.requeue_interrupted() == 1
    assert database.get_job(job.id).status == st.JOB_QUEUED


def test_stage_bookkeeping_counts_attempts(database: Database) -> None:
    job = database.create_job(filename="a.wav", title="A", suffix=".wav")
    database.set_stage(job.id, "decode", st.RUNNING)
    database.set_stage(job.id, "decode", st.FAILED, "ffmpeg exploded")
    stored = database.get_job(job.id)
    assert stored.stages["decode"]["status"] == st.FAILED
    assert stored.stages["decode"]["attempts"] == 1
    assert stored.stages["decode"]["error"] == "ffmpeg exploded"
    database.set_stage(job.id, "decode", st.RUNNING)
    assert database.get_job(job.id).stages["decode"]["attempts"] == 2


def test_reset_stages_clears_downstream_only(database: Database) -> None:
    job = database.create_job(filename="a.wav", title="A", suffix=".wav")
    for name in st.STAGES:
        database.set_stage(job.id, name, st.DONE)
    reset = database.reset_stages(job.id, "render")
    assert reset == ["render", "summarize"]
    stored = database.get_job(job.id)
    assert stored.status == st.JOB_QUEUED
    assert stored.stage_status("diarize") == st.DONE
    assert stored.stage_status("render") == st.PENDING
    assert stored.finished_at is None


def test_speaker_stats_keep_assigned_names(database: Database) -> None:
    job = database.create_job(filename="a.wav", title="A", suffix=".wav")
    database.upsert_speaker_stats(
        job.id,
        [
            {"number": 1, "segments": 10, "minutes": 3.5, "f0": 120.0, "gender": "M"},
            {"number": 2, "segments": 4, "minutes": 1.0, "f0": 210.0, "gender": "F"},
        ],
    )
    database.set_speaker_names(job.id, {1: "Иван"})
    database.upsert_speaker_stats(
        job.id,
        [
            {"number": 1, "segments": 12, "minutes": 4.0, "f0": 118.0, "gender": "M"},
        ],
    )
    speakers = database.get_speakers(job.id)
    assert [(s.number, s.label()) for s in speakers] == [(1, "Иван")]
    assert database.names_by_number(job.id) == {1: "Иван"}


def test_speaker_name_can_be_cleared(database: Database) -> None:
    job = database.create_job(filename="a.wav", title="A", suffix=".wav")
    database.upsert_speaker_stats(job.id, [{"number": 1, "segments": 1, "minutes": 0.1}])
    database.set_speaker_names(job.id, {1: "Оля"})
    database.set_speaker_names(job.id, {1: "   "})
    assert database.names_by_number(job.id) == {1: "Спикер 1"}


def test_meta_roundtrip(database: Database) -> None:
    assert database.get_meta("worker_heartbeat") is None
    database.set_meta("worker_heartbeat", "2026-12-01T10:00:00+00:00")
    database.set_meta("worker_heartbeat", "2026-12-01T10:00:05+00:00")
    assert database.get_meta("worker_heartbeat").endswith("10:00:05+00:00")


def test_delete_job_removes_speakers(database: Database) -> None:
    job = database.create_job(filename="a.wav", title="A", suffix=".wav")
    database.upsert_speaker_stats(job.id, [{"number": 1, "segments": 1, "minutes": 0.1}])
    database.delete_job(job.id)
    assert database.get_job(job.id) is None
    assert database.get_speakers(job.id) == []


def test_database_reports_unwritable_data_dir(tmp_path: Path) -> None:
    """Каталог данных недоступен для записи — ошибка внятная,
    а не «unable to open database file»."""
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(ConfigError, match="not writable"):
        Database(not_a_dir / "sub" / "muninn.db")
