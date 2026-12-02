"""Re-clustering: change the number of speakers from saved embeddings.

The whole point of this feature is that it must not touch VAD, ECAPA or STT — so
the tests build ``embs.npz`` by hand (three well separated voice groups), run the
worker, and assert the fake gateway received zero STT calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import tone
from muninn import stages as st
from muninn.config import Settings
from muninn.db import Database
from muninn.errors import PipelineError
from muninn.paths import JobPaths
from muninn.pipeline import audio, diarize
from muninn.worker import Worker

SEGMENTS = 12
SEGMENT_S = 2.0
GROUP = 4  # segments per voice group


def _vectors() -> np.ndarray:
    """A and B are close (cosine distance ~0.17), C is far (~0.71).

    So the automatic threshold (0.65) sees two speakers, while k=3 splits the
    third one out — exactly the situation the owner hit on a real call.
    """
    base = np.zeros((3, 8), dtype=np.float32)
    base[0, 0] = 1.0
    base[0, 3] = 0.3
    base[1, 0] = 1.0
    base[1, 3] = -0.3
    base[2, 1] = 1.0
    base[2, 3] = 0.3
    return np.repeat(base / np.linalg.norm(base, axis=1, keepdims=True), GROUP, axis=0)


def _meta() -> list[dict[str, Any]]:
    return [
        {
            "start": round(index * SEGMENT_S, 3),
            "end": round(index * SEGMENT_S + SEGMENT_S, 3),
            "dur": SEGMENT_S,
        }
        for index in range(SEGMENTS)
    ]


def _prepare(settings: Settings, db: Database) -> JobPaths:
    """A job that already went through decode/diarize/transcribe with 2 speakers."""
    job = db.create_job(filename="созвон.mp4", title="Созвон", suffix=".mp4")
    paths = JobPaths(settings.jobs_dir, job.id)
    paths.ensure()

    sample_rate = settings.sample_rate
    pcm = np.concatenate(
        [tone(SEGMENT_S, sample_rate, 120.0 + 60.0 * (index % 3)) for index in range(SEGMENTS)]
    )
    paths.mono.write_bytes(audio.wav_bytes(pcm, sample_rate))

    meta = _meta()
    np.savez_compressed(
        paths.embeddings,
        embs=_vectors(),
        meta_json=json.dumps(meta),
        has_emb=np.array([True] * SEGMENTS, dtype=bool),
    )
    auto_labels = [1 if index < 2 * GROUP else 2 for index in range(SEGMENTS)]
    paths.segments.write_text(
        json.dumps(
            {
                "backend": "silero-ecapa",
                "mode": "auto",
                "threshold": settings.diar_threshold,
                "n_speakers": 2,
                "sweep": [],
                "speakers": [],
                "segments": [dict(m, speaker=s) for m, s in zip(meta, auto_labels, strict=True)],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    # chunks of two segments each, all already transcribed
    chunks = [
        {
            "start": meta[pair * 2]["start"],
            "end": meta[pair * 2 + 1]["end"],
            "speaker": auto_labels[pair * 2],
            "text": f"реплика {pair + 1}",
        }
        for pair in range(SEGMENTS // 2)
    ]
    paths.transcript_json.write_text(
        json.dumps({"version": 1, "chunks": chunks}, ensure_ascii=False), encoding="utf-8"
    )
    for name in st.STAGES:
        db.set_stage(job.id, name, st.DONE)
    db.set_status(job.id, st.JOB_DONE)
    db.upsert_speaker_stats(job.id, [{"number": 1, "segments": 8, "minutes": 0.27}])
    db.set_speaker_names(job.id, {1: "Анна"})
    return paths


def _stt_calls(gateway: Any) -> int:
    return len(gateway.calls["stt"])


def _request_count(db: Database, job_id: str, count: int | None) -> None:
    """What the API does: remember the count and requeue from the diarize stage."""
    db.set_speaker_count(job_id, count)
    db.reset_stages(job_id, "diarize")


def test_manual_count_relabels_without_any_stt_call(
    settings: Settings, db: Database, gateway: Any
) -> None:
    """k=3 из embs.npz: три спикера, тексты на месте, STT не трогается вообще."""
    paths = _prepare(settings, db)
    job = db.get_job(paths.dir.name)
    assert job is not None
    before = _stt_calls(gateway)

    _request_count(db, job.id, 3)
    assert Worker(settings, db).run_once() is True

    done = db.get_job(job.id)
    assert done is not None and done.status == st.JOB_DONE, done.error
    payload = json.loads(paths.segments.read_text(encoding="utf-8"))
    assert payload["mode"] == "manual"
    assert payload["requested_n_speakers"] == 3
    assert payload["n_speakers"] == 3
    assert payload["backend"] == "silero-ecapa"
    assert sorted({segment["speaker"] for segment in payload["segments"]}) == [1, 2, 3]

    chunks = json.loads(paths.transcript_json.read_text(encoding="utf-8"))["chunks"]
    assert [chunk["text"] for chunk in chunks] == [f"реплика {i + 1}" for i in range(6)]
    assert [chunk["speaker"] for chunk in chunks] == [1, 1, 2, 2, 3, 3]
    assert _stt_calls(gateway) == before, "re-clustering must not call STT"

    transcript_md = paths.transcript_md.read_text(encoding="utf-8")
    assert "Спикер 3" in transcript_md
    # имя сохранённого спикера осталось, новые номера — на дефолте
    assert "Анна" in transcript_md
    assert {speaker.number for speaker in db.get_speakers(job.id)} == {1, 2, 3}
    assert db.get_speakers(job.id)[0].name == "Анна"
    assert db.get_speakers(job.id)[2].name is None


def test_auto_reset_returns_to_the_threshold_answer(
    settings: Settings, db: Database, gateway: Any
) -> None:
    paths = _prepare(settings, db)
    job = db.get_job(paths.dir.name)
    assert job is not None
    before = _stt_calls(gateway)

    _request_count(db, job.id, 3)
    assert Worker(settings, db).run_once() is True
    assert json.loads(paths.segments.read_text(encoding="utf-8"))["n_speakers"] == 3

    _request_count(db, job.id, None)
    assert Worker(settings, db).run_once() is True
    payload = json.loads(paths.segments.read_text(encoding="utf-8"))
    assert payload["mode"] == "auto"
    assert payload["threshold"] == pytest.approx(settings.diar_threshold)
    assert payload["n_speakers"] == 2
    assert _stt_calls(gateway) == before


def test_one_speaker_is_allowed(settings: Settings, db: Database) -> None:
    paths = _prepare(settings, db)
    job = db.get_job(paths.dir.name)
    assert job is not None
    _request_count(db, job.id, 1)
    assert Worker(settings, db).run_once() is True
    payload = json.loads(paths.segments.read_text(encoding="utf-8"))
    assert payload["n_speakers"] == 1
    assert {segment["speaker"] for segment in payload["segments"]} == {1}


def test_recluster_without_embeddings_is_an_error(settings: Settings, db: Database) -> None:
    from muninn.pipeline.runner import build_context

    paths = _prepare(settings, db)
    paths.embeddings.unlink()
    job = db.get_job(paths.dir.name)
    assert job is not None
    ctx = build_context(db, settings, job)
    with pytest.raises(PipelineError, match=r"embs\.npz is missing"):
        diarize.recluster_from_embeddings(ctx, 3)


def test_recluster_rejects_more_speakers_than_segments(settings: Settings, db: Database) -> None:
    from muninn.pipeline.runner import build_context

    paths = _prepare(settings, db)
    job = db.get_job(paths.dir.name)
    assert job is not None
    ctx = build_context(db, settings, job)
    with pytest.raises(PipelineError, match="cannot split"):
        diarize.recluster_from_embeddings(ctx, SEGMENTS + 1)


def test_api_speaker_count(client: Any, settings: Settings, db: Database) -> None:
    job_id = _prepare(settings, db).dir.name
    response = client.put(f"/api/jobs/{job_id}/speakers/count", json={"n_speakers": 3})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["job"]["n_speakers"] == 3
    assert body["max_speakers"] == SEGMENTS
    assert body["requeued_stages"][0] == "diarize"
    assert client.get(f"/api/jobs/{job_id}").json()["max_speakers"] == SEGMENTS


def test_api_speaker_count_validation(client: Any, settings: Settings, db: Database) -> None:
    job_id = _prepare(settings, db).dir.name
    url = f"/api/jobs/{job_id}/speakers/count"
    # больше, чем голосовых сегментов
    assert client.put(url, json={"n_speakers": SEGMENTS + 1}).status_code == 422
    # вне диапазона 1..16
    assert client.put(url, json={"n_speakers": 0}).status_code == 422
    assert client.put(url, json={"n_speakers": 17}).status_code == 422
    # null — сброс в авто
    assert client.put(url, json={"n_speakers": None}).status_code == 200
    assert client.get(f"/api/jobs/{job_id}").json()["job"]["n_speakers"] is None


def test_api_speaker_count_needs_diarization(client: Any, uploaded: dict[str, Any]) -> None:
    job_id = uploaded["job"]["id"]
    response = client.put(f"/api/jobs/{job_id}/speakers/count", json={"n_speakers": 2})
    assert response.status_code == 409


def test_embeddings_cache_roundtrip(tmp_path: Path) -> None:
    npz = tmp_path / "embs.npz"
    meta = _meta()
    np.savez_compressed(
        npz, embs=_vectors(), meta_json=json.dumps(meta), has_emb=np.array([True] * SEGMENTS)
    )
    matrix, loaded_meta, has_emb = diarize.load_embeddings(npz)
    assert matrix.shape == (SEGMENTS, 8)
    assert loaded_meta == meta
    assert all(has_emb)
    assert diarize.load_embeddings(tmp_path / "missing.npz") is None
    broken = tmp_path / "broken.npz"
    np.savez_compressed(broken, embs=np.zeros((2, 4), dtype=np.float32))
    assert diarize.load_embeddings(broken) is None
