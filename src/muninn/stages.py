"""Pipeline stage names and their fixed order.

Stages run strictly in this order; a retry of stage X resets X and everything
after it, because downstream artifacts are derived from it.
"""

from __future__ import annotations

STAGES: tuple[str, ...] = ("decode", "diarize", "transcribe", "render", "summarize")

PENDING = "pending"
RUNNING = "running"
DONE = "done"
FAILED = "failed"

JOB_QUEUED = "queued"
JOB_RUNNING = "running"
JOB_DONE = "done"
JOB_FAILED = "failed"
JOB_CANCELING = "canceling"
JOB_CANCELED = "canceled"

TERMINAL_STATUSES = frozenset({JOB_DONE, JOB_FAILED, JOB_CANCELED})


def stage_index(name: str) -> int:
    return STAGES.index(name)


def from_stage(name: str) -> tuple[str, ...]:
    """The stage itself plus every stage that depends on it."""
    return STAGES[stage_index(name) :]
