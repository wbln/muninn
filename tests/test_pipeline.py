"""End-to-end pipeline: upload -> decode -> (mocked) diarize -> STT -> render -> summary.

What is mocked and why:
* the LiteLLM gateway is a local fake HTTP server (conftest.FakeGateway) — the
  real STT alias is broken on the gateway and must not be touched here;
* the ECAPA/torch diarizer is replaced by a cheap energy+pitch segmenter, so the
  cycle runs in milliseconds without model weights. The real diarizer is covered
  by test_real_diarization.py and the clustering itself by test_cluster.py.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from muninn import stages as st
from muninn.config import Settings
from muninn.db import Database
from muninn.errors import PipelineError
from muninn.pipeline import audio, cluster
from muninn.worker import Worker


def install_fake_diarizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the torch diarizer with an energy/pitch segmenter (2 voices by pitch)."""

    def fake_diarize(ctx: Any) -> dict[str, Any]:
        settings = ctx.settings
        sample_rate = settings.sample_rate
        pcm = audio.read_pcm(ctx.paths.mono).astype(np.float64)
        window = int(0.4 * sample_rate)
        active: list[dict[str, float]] = []
        for start in range(0, max(1, len(pcm) - window), window):
            frame = pcm[start : start + window]
            if frame.size < window // 2:
                break
            if float(np.sqrt(np.mean(frame**2))) < 400:
                continue
            ctx.report((start + window) / len(pcm))
            active.append(
                {
                    "start": start / sample_rate,
                    "end": (start + window) / sample_rate,
                    "f0": cluster.estimate_f0(frame, sample_rate),
                }
            )
        if not active:
            raise PipelineError("fake VAD found no speech")
        merged = [dict(active[0])]
        for item in active[1:]:
            if item["start"] - merged[-1]["end"] <= 0.001:
                merged[-1]["end"] = item["end"]
            else:
                merged.append(dict(item))
        for item in merged:
            item["dur"] = round(item["end"] - item["start"], 3)
            item["start"] = round(item["start"], 3)
            item["end"] = round(item["end"], 3)
            item["speaker"] = 1 if item["f0"] < 170 else 2

        numbers = sorted({item["speaker"] for item in merged})
        speakers = []
        for number in numbers:
            group = [item for item in merged if item["speaker"] == number]
            speakers.append(
                {
                    "number": number,
                    "segments": len(group),
                    "minutes": round(sum(item["dur"] for item in group) / 60, 3),
                    "f0": round(float(np.median([item["f0"] for item in group])), 1),
                    "gender": "F" if float(np.median([i["f0"] for i in group])) > 160 else "M",
                }
            )
        np.savez(ctx.paths.embeddings, embs=np.zeros((len(merged), 8), dtype=np.float32))
        payload = {
            "threshold": settings.diar_threshold,
            "n_speakers": len(numbers),
            "sweep": [],
            "speakers": speakers,
            "segments": merged,
        }
        ctx.paths.segments.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return payload

    monkeypatch.setattr("muninn.pipeline.diarize.diarize", fake_diarize)


@pytest.fixture
def pipeline(
    client: Any, settings: Settings, db: Database, monkeypatch: pytest.MonkeyPatch
) -> Worker:
    install_fake_diarizer(monkeypatch)
    return Worker(settings, db)


def test_full_cycle_upload_to_done(
    client: Any, pipeline: Worker, gateway: Any, settings: Settings, uploaded: dict[str, Any]
) -> None:
    job_id = uploaded["job"]["id"]
    assert uploaded["job"]["status"] == st.JOB_QUEUED

    assert pipeline.run_once() is True

    detail = client.get(f"/api/jobs/{job_id}").json()
    job = detail["job"]
    assert job["status"] == st.JOB_DONE, job["error"]
    assert [stage["status"] for stage in detail["stages"]] == [st.DONE] * len(st.STAGES)
    assert job["duration_s"] and job["duration_s"] > 10

    # the gateway really was called over HTTP with the documented contract
    assert gateway.calls["stt"], "STT was never called"
    first_call = gateway.calls["stt"][0]
    assert first_call["model"] == "STT"
    assert first_call["auth"] == "Bearer test-key"
    assert first_call["audio_bytes"] > 1000
    assert gateway.calls["chat"][0]["model"] == "QwenMedium"

    paths = settings.jobs_dir / job_id
    for name in (
        "01_mono.wav",
        "embs.npz",
        "segments.json",
        "transcript.json",
        "transcript.md",
        "summary.md",
    ):
        assert (paths / name).exists(), f"missing artifact {name}"

    transcript_md = (paths / "transcript.md").read_text(encoding="utf-8")
    assert "Транскрипт встречи — встреча команды" in transcript_md
    assert "**Спикер 1** [" in transcript_md and "**Спикер 2** [" in transcript_md

    turns = detail["turns"]
    assert len(turns) >= 4
    assert {turn["speaker"] for turn in turns} == {1, 2}
    assert all(turn["text"] for turn in turns)
    assert turns[0]["ts"].count(":") == 1

    speakers = {speaker["number"]: speaker for speaker in detail["speakers"]}
    assert set(speakers) == {1, 2}
    assert speakers[1]["minutes"] > 0
    assert speakers[1]["gender"] == "M" and speakers[2]["gender"] == "F"

    assert "Саммари" in detail["summary_md"]


def test_rename_speakers_regenerates_transcript_and_summary(
    client: Any, pipeline: Worker, gateway: Any, uploaded: dict[str, Any]
) -> None:
    job_id = uploaded["job"]["id"]
    pipeline.run_once()

    response = client.put(
        f"/api/jobs/{job_id}/speakers",
        json={"speakers": [{"number": 1, "name": "Иван"}, {"number": 2, "name": "Мария"}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["requeued_stages"] == ["render", "summarize"]
    assert body["job"]["status"] == st.JOB_QUEUED

    stt_calls_before = len(gateway.calls["stt"])
    pipeline.run_once()

    detail = client.get(f"/api/jobs/{job_id}").json()
    assert detail["job"]["status"] == st.JOB_DONE
    assert len(gateway.calls["stt"]) == stt_calls_before, "STT must not re-run on rename"
    transcript_md = detail["transcript_md"] or ""
    assert "**Иван** [" in transcript_md and "**Мария** [" in transcript_md
    assert "Спикер 1" not in transcript_md
    assert detail["turns"][0]["label"] in {"Иван", "Мария"}
    # the summary prompt carries the human names
    assert "Иван" in gateway.calls["chat"][-1]["messages"][-1]["content"]


def test_stage_failure_is_reported_and_retry_resumes_from_that_stage(
    client: Any, pipeline: Worker, gateway: Any, uploaded: dict[str, Any]
) -> None:
    job_id = uploaded["job"]["id"]
    gateway.fail_next = 99

    pipeline.run_once()
    detail = client.get(f"/api/jobs/{job_id}").json()
    assert detail["job"]["status"] == st.JOB_FAILED
    assert "transcribe" in (detail["job"]["error"] or "")
    by_name = {stage["name"]: stage for stage in detail["stages"]}
    assert by_name["decode"]["status"] == st.DONE
    assert by_name["diarize"]["status"] == st.DONE
    assert by_name["transcribe"]["status"] == st.FAILED
    assert by_name["summarize"]["status"] == st.PENDING
    assert by_name["transcribe"]["attempts"] == 1
    assert "HTTP 500" in (detail["job"]["error"] or "")
    assert gateway.requests >= 2, "the gateway client did not retry"

    gateway.fail_next = 0
    retry = client.post(f"/api/jobs/{job_id}/retry", json={"stage": "transcribe"}).json()
    assert retry["requeued_stages"] == ["transcribe", "render", "summarize"]
    assert client.get(f"/api/jobs/{job_id}").json()["job"]["status"] == st.JOB_QUEUED

    pipeline.run_once()
    after = client.get(f"/api/jobs/{job_id}").json()
    assert after["job"]["status"] == st.JOB_DONE
    assert after["stages"][0]["attempts"] == 1, "decode must not have re-run"


def test_transcribe_resumes_from_its_checkpoint(
    client: Any, pipeline: Worker, gateway: Any, uploaded: dict[str, Any], settings: Settings
) -> None:
    """A retried transcribe stage keeps the chunks it already recognized."""
    job_id = uploaded["job"]["id"]
    pipeline.run_once()
    chunks = json.loads(
        (settings.jobs_dir / job_id / "transcript.json").read_text(encoding="utf-8")
    )["chunks"]
    assert all(chunk["text"] for chunk in chunks)

    calls_before = len(gateway.calls["stt"])
    client.post(f"/api/jobs/{job_id}/retry", json={"stage": "transcribe"})
    pipeline.run_once()
    assert len(gateway.calls["stt"]) == calls_before, "checkpoint was ignored, STT re-ran"


def test_cancel_a_queued_job(client: Any, pipeline: Worker, uploaded: dict[str, Any]) -> None:
    job_id = uploaded["job"]["id"]
    assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
    assert client.get(f"/api/jobs/{job_id}").json()["job"]["status"] == st.JOB_CANCELED
    assert pipeline.run_once() is False


def test_diarize_failure_marks_the_job_failed(
    client: Any,
    settings: Settings,
    db: Database,
    uploaded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(ctx: Any) -> dict[str, Any]:
        raise PipelineError("VAD found no speech in the recording")

    monkeypatch.setattr("muninn.pipeline.diarize.diarize", broken)
    Worker(settings, db).run_once()
    job = client.get(f"/api/jobs/{uploaded['job']['id']}").json()["job"]
    assert job["status"] == st.JOB_FAILED
    assert "no speech" in (job["error"] or "")


def test_shutdown_requeues_the_running_job(
    client: Any,
    settings: Settings,
    db: Database,
    uploaded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def stopping(ctx: Any) -> dict[str, Any]:
        ctx.stop.request_shutdown()
        ctx.check_stop()
        raise AssertionError("unreachable")

    monkeypatch.setattr("muninn.pipeline.diarize.diarize", stopping)
    worker = Worker(settings, db)
    assert worker.run_once() is True
    assert client.get(f"/api/jobs/{uploaded['job']['id']}").json()["job"]["status"] == st.JOB_QUEUED


def test_stage_functions_are_registered_in_order() -> None:
    from muninn.pipeline import runner

    assert isinstance(runner.STAGE_FUNCS, dict)
    assert list(runner.STAGE_FUNCS) == list(st.STAGES)
    assert callable(runner.STAGE_FUNCS["decode"])


def test_merge_segments_glues_same_speaker_chunks() -> None:
    from muninn.pipeline.transcribe import merge_segments

    segments = [
        {"start": 0.0, "end": 1.0, "speaker": 1},
        {"start": 1.5, "end": 2.0, "speaker": 1},
        {"start": 2.2, "end": 3.0, "speaker": 2},
        {"start": 20.0, "end": 24.0, "speaker": 2},  # too far: new chunk
    ]
    chunks = merge_segments(segments, gap_s=2.0, max_chunk_s=25.0)
    assert [(c["start"], c["end"], c["speaker"]) for c in chunks] == [
        (0.0, 2.0, 1),
        (2.2, 3.0, 2),
        (20.0, 24.0, 2),
    ]


def test_max_chunk_length_is_respected() -> None:
    from muninn.pipeline.transcribe import merge_segments

    segments = [{"start": float(i * 5), "end": float(i * 5 + 5), "speaker": 1} for i in range(8)]
    chunks = merge_segments(segments, gap_s=2.0, max_chunk_s=25.0)
    assert all(chunk["end"] - chunk["start"] <= 25.0 for chunk in chunks)
    assert len(chunks) == 2


def test_render_helpers() -> None:
    from muninn.pipeline import render

    assert render.fmt_ts(0) == "00:00"
    assert render.fmt_ts(75) == "01:15"
    assert render.fmt_ts(3725) == "01:02:05"
    turns = render.merge_turns(
        [
            {"start": 0.0, "end": 1.0, "speaker": 1, "text": "привет"},
            {"start": 1.0, "end": 2.0, "speaker": 1, "text": "миру"},
            {"start": 2.0, "end": 3.0, "speaker": 2, "text": "   "},
        ]
    )
    assert turns == [{"speaker": 1, "start": 0.0, "end": 2.0, "text": "привет миру"}]
    markdown = render.render_markdown("Тест", render.decorate(turns, {1: "Иван"}), [])
    assert "**Иван** [00:00] привет миру" in markdown


def test_summary_prompt_is_wellformed() -> None:
    from muninn.pipeline.summary import build_messages, transcript_block

    turns = [{"ts": "00:01", "label": "Иван", "text": "текст"}]
    messages = build_messages("Встреча", turns, max_chars=10_000)
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "## Задачи" in messages[0]["content"]
    assert "[00:01] Иван: текст" in messages[1]["content"]

    long_turns = [{"ts": "00:00", "label": "A", "text": "x" * 100} for _ in range(50)]
    body, truncated = transcript_block(long_turns, max_chars=1000)
    assert truncated and "пропущена" in body and len(body) < 50 * 100


def test_builtin_fake_backend_splits_the_two_voices(
    settings: Settings, db: Database, wav_bytes: bytes
) -> None:
    """MUNINN_DIAR_BACKEND=fake: тот же контракт без torch — для самопроверки развёртывания."""
    from dataclasses import replace

    from muninn.paths import JobPaths
    from muninn.pipeline import diarize
    from muninn.pipeline.runner import build_context

    job = db.create_job(filename="voices.wav", title="Встреча", suffix=".wav")
    paths = JobPaths(settings.jobs_dir, job.id)
    paths.ensure()
    paths.source.write_bytes(wav_bytes)
    audio.to_mono(paths.source, paths.mono, settings.sample_rate)

    payload = diarize.diarize(build_context(db, replace(settings, diar_backend="fake"), job))
    assert payload["backend"] == "fake"
    assert payload["n_speakers"] == 2
    assert {speaker["number"] for speaker in payload["speakers"]} == {1, 2}
    assert paths.segments.exists()
    assert json.loads(paths.segments.read_text(encoding="utf-8"))["n_speakers"] == 2


# ------------------------------------------------- UI settings over the env models


def test_settings_models_override_env(
    client: Any, pipeline: Worker, gateway: Any, db: Database, uploaded: dict[str, Any]
) -> None:
    """Модели из config (meta) переопределяют env на уровне пайплайна."""
    db.set_setting("stt_model", "GigaAM-v4")
    db.set_setting("summary_model", "QwenBig")
    assert pipeline.run_once() is True
    assert gateway.calls["stt"], "STT was never called"
    assert gateway.calls["stt"][0]["model"] == "GigaAM-v4"
    assert gateway.calls["chat"][0]["model"] == "QwenBig"


def test_settings_chat_model_as_stt_surfaces_gateway_error(
    client: Any, pipeline: Worker, gateway: Any, db: Database, uploaded: dict[str, Any]
) -> None:
    """Выбрал chat-модель как STT — её ответ гейтвея виден в ошибке стадии."""
    gateway.stt_reject = {"QwenMedium"}
    db.set_setting("stt_model", "QwenMedium")
    assert pipeline.run_once() is True
    detail = client.get(f"/api/jobs/{uploaded['job']['id']}").json()
    assert detail["job"]["status"] == st.JOB_FAILED
    transcribe_stage = next(s for s in detail["stages"] if s["name"] == "transcribe")
    assert transcribe_stage["status"] == st.FAILED
    assert "HTTP 400" in transcribe_stage["error"]
    assert "Unsupported QwenMedium for /audio/transcriptions" in transcribe_stage["error"]


# ------------------------------------------------------- meeting description


def test_description_from_upload_enters_prompt(
    client: Any, pipeline: Worker, gateway: Any, wav_bytes: bytes
) -> None:
    response = client.post(
        "/api/jobs",
        files={"file": ("встреча.wav", wav_bytes, "audio/wav")},
        data={"description": "Сверка бэклога с подрядчиком"},
    )
    assert response.status_code == 201
    assert pipeline.run_once() is True
    prompt = gateway.calls["chat"][-1]["messages"][-1]["content"]
    assert "Контекст встречи от пользователя: Сверка бэклога с подрядчиком" in prompt
    assert "Составь саммари с учётом этого контекста" in prompt


def test_description_edit_requeues_summarize_only(
    client: Any, pipeline: Worker, gateway: Any, uploaded: dict[str, Any]
) -> None:
    job_id = uploaded["job"]["id"]
    assert pipeline.run_once() is True
    assert "Контекст встречи" not in gateway.calls["chat"][-1]["messages"][-1]["content"]
    chats, stts = len(gateway.calls["chat"]), len(gateway.calls["stt"])

    edit = client.put(f"/api/jobs/{job_id}", json={"description": "Обсуждали релиз 4.2"})
    assert edit.json()["requeued_stages"] == ["summarize"]
    assert pipeline.run_once() is True
    assert len(gateway.calls["stt"]) == stts, "STT не должен перезапускаться"
    assert len(gateway.calls["chat"]) == chats + 1, "саммари должен пересобраться ровно раз"
    prompt = gateway.calls["chat"][-1]["messages"][-1]["content"]
    assert "Контекст встречи от пользователя: Обсуждали релиз 4.2" in prompt

    # PUT без изменения — no-op: ни записи, ни requeue
    repeat = client.put(f"/api/jobs/{job_id}", json={"description": "Обсуждали релиз 4.2"})
    assert repeat.json()["requeued_stages"] == []


def test_title_edit_still_requeues_from_render(
    client: Any, pipeline: Worker, uploaded: dict[str, Any]
) -> None:
    job_id = uploaded["job"]["id"]
    assert pipeline.run_once() is True
    edit = client.put(f"/api/jobs/{job_id}", json={"title": "Новое название"})
    assert edit.json()["requeued_stages"] == ["render", "summarize"]
