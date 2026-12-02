"""Stage registry and the runner that walks one job through the pipeline.

Every stage is a plain function over ``JobContext`` that reads the artifacts of
the previous stage and writes its own, so any stage can be re-run on its own
without restarting the whole job.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from .. import stages as st
from ..config import Settings
from ..db import Database, Job
from ..errors import JobAborted, PipelineError, ShutdownRequested
from ..paths import JobPaths
from . import audio, diarize, render, summary, transcribe
from .context import JobContext, ProgressWriter, StopSignal
from .gateway import GatewayClient

log = logging.getLogger("muninn.runner")


def stage_decode(ctx: JobContext) -> None:
    """Any input container -> 01_mono.wav (mono, 16 bit, target sample rate)."""
    source = ctx.paths.source
    if not source.exists():
        raise PipelineError(f"source file is missing: {source.name}")
    ctx.report(0.05, force=True)
    audio.to_mono(source, ctx.paths.mono, ctx.settings.sample_rate)
    duration = audio.probe_duration(source)
    if duration is None:
        duration = len(audio.read_pcm(ctx.paths.mono)) / ctx.settings.sample_rate
    ctx.db.set_duration(ctx.job.id, duration)
    ctx.report(1.0, force=True)


def stage_diarize(ctx: JobContext) -> None:
    """VAD + ECAPA + clustering -> segments.json, speaker stats into the DB.

    A job flagged for re-clustering re-cuts the saved embeddings instead, which is
    what makes "there were more than two people" a seconds-long edit.
    """
    payload = diarize.diarize(ctx)
    ctx.db.clear_recluster(ctx.job.id)
    ctx.db.upsert_speaker_stats(ctx.job.id, payload["speakers"])
    log.info("diarized into %d speakers (%s)", payload["n_speakers"], payload.get("mode", "auto"))


def stage_render(ctx: JobContext) -> None:
    """transcript.json + names from the DB -> transcript.md (cheap, re-run on rename)."""
    if not ctx.paths.transcript_json.exists():
        raise PipelineError("transcript.json is missing — run the transcribe stage first")
    chunks = json.loads(ctx.paths.transcript_json.read_text(encoding="utf-8"))["chunks"]
    names = ctx.db.names_by_number(ctx.job.id)
    turns = render.decorate(render.merge_turns(chunks), names)
    speakers = render.speaker_rows(_speaker_stats(ctx), names)
    stt_label = ctx.db.get_setting("stt_model") or ctx.settings.stt_model
    ctx.paths.transcript_md.write_text(
        render.render_markdown(ctx.job.title, turns, speakers, stt_label=stt_label),
        encoding="utf-8",
    )
    ctx.report(1.0, force=True)


def stage_transcribe(ctx: JobContext) -> None:
    """Chunks -> STT over the gateway -> transcript.json."""
    # models are resolved at stage start: a settings change affects the next
    # run/retry, never the stage that is already in flight
    client = GatewayClient(ctx.settings, stt_model=ctx.db.get_setting("stt_model"))
    transcribe.transcribe(ctx, client)


def stage_summarize(ctx: JobContext) -> None:
    """Transcript with names -> summary.md through the chat model."""
    client = GatewayClient(ctx.settings, summary_model=ctx.db.get_setting("summary_model"))
    summary.summarize(ctx, client)


STAGE_FUNCS: dict[str, Callable[[JobContext], None]] = {
    "decode": stage_decode,
    "diarize": stage_diarize,
    "transcribe": stage_transcribe,
    "render": stage_render,
    "summarize": stage_summarize,
}


def _speaker_stats(ctx: JobContext) -> list[dict[str, Any]]:
    if not ctx.paths.segments.exists():
        return []
    return json.loads(ctx.paths.segments.read_text(encoding="utf-8")).get("speakers", [])


def build_context(db: Database, settings: Settings, job: Job) -> JobContext:
    paths = JobPaths(settings.jobs_dir, job.id)
    return JobContext(
        job=job,
        paths=paths,
        settings=settings,
        db=db,
        progress=ProgressWriter(db, job.id, job.stage or "", settings.progress_write_interval_s),
        stop=StopSignal(db, job.id, settings.progress_write_interval_s),
    )


class JobRunner:
    """Runs one job to completion, stage by stage, recording everything in the DB."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    def run(self, job: Job) -> str:
        ctx = build_context(self.db, self.settings, job)
        for stage in st.STAGES:
            job = self.db.get_job(job.id) or job
            ctx.job = job  # stages read job-level intent (e.g. a requested speaker count)
            if job.stage_status(stage) == st.DONE:
                continue
            self.db.set_stage(job.id, stage, st.RUNNING)
            self.db.set_progress(job.id, stage, 0.0)
            ctx.progress = ProgressWriter(
                self.db, job.id, stage, self.settings.progress_write_interval_s
            )
            log.info("job %s: stage %s started", job.id, stage)
            try:
                STAGE_FUNCS[stage](ctx)
            except ShutdownRequested as exc:
                self.db.set_stage(job.id, stage, st.PENDING)
                self.db.set_status(job.id, st.JOB_QUEUED, str(exc))
                log.warning("job %s requeued: %s", job.id, exc)
                return st.JOB_QUEUED
            except JobAborted as exc:
                self.db.set_stage(job.id, stage, st.PENDING, str(exc))
                self.db.set_status(job.id, st.JOB_CANCELED, str(exc))
                log.warning("job %s canceled: %s", job.id, exc)
                return st.JOB_CANCELED
            except Exception as exc:
                message = str(exc) or type(exc).__name__
                if not isinstance(exc, PipelineError):
                    message = f"{type(exc).__name__}: {message}"
                log.exception("job %s failed in stage %s", job.id, stage)
                self.db.set_stage(job.id, stage, st.FAILED, message)
                self.db.set_status(job.id, st.JOB_FAILED, f"{stage}: {message}")
                return st.JOB_FAILED
            self.db.set_stage(job.id, stage, st.DONE)
            log.info("job %s: stage %s done", job.id, stage)
        self.db.set_status(job.id, st.JOB_DONE)
        self.db.set_progress(job.id, st.STAGES[-1], 1.0)
        return st.JOB_DONE
