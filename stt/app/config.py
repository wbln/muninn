"""Runtime configuration for gigaam-stt.

Everything is driven by environment variables (see README.md).  Nothing here
imports torch, so the module is cheap to import before torch is configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Public model id served through the OpenAI-compatible API.
MODEL_ID = "gigaam-v4"


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _read_first(paths) -> str | None:
    for path in paths:
        try:
            with open(path) as handle:
                return handle.read().strip()
        except OSError:
            continue
    return None


def cgroup_cpu_quota() -> int | None:
    """CPU limit of the current container/cgroup, in whole cores (None if unset)."""
    # cgroup v2: "<quota> <period>" or "max <period>"
    raw = _read_first(["/sys/fs/cgroup/cpu.max"])
    if raw:
        parts = raw.split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                quota, period = float(parts[0]), float(parts[1])
                if quota > 0 and period > 0:
                    return max(1, int(round(quota / period)))
            except ValueError:
                pass
    # cgroup v1
    quota = _read_first(["/sys/fs/cgroup/cpu/cpu.cfs_quota_us"])
    period = _read_first(["/sys/fs/cgroup/cpu/cpu.cfs_period_us"])
    try:
        if quota and period:
            quota_f, period_f = float(quota), float(period)
            if quota_f > 0 and period_f > 0:
                return max(1, int(round(quota_f / period_f)))
    except ValueError:
        pass
    return None


def resolve_threads() -> int:
    """Intra-op thread count: explicit env > cgroup limit > affinity mask."""
    for name in ("GIGAAM_THREADS", "OMP_NUM_THREADS"):
        value = _env_int(name, 0)
        if value > 0:
            return min(value, 64)
    quota = cgroup_cpu_quota()
    if quota:
        return quota
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # non-Linux
        return max(1, os.cpu_count() or 1)


@dataclass
class Settings:
    model_dir: str = field(default_factory=lambda: _env_str("GIGAAM_MODEL_DIR", "/models/gigaam"))
    model_name: str = field(default_factory=lambda: _env_str("GIGAAM_MODEL_NAME", "v4_rnnt"))
    head: str = field(default_factory=lambda: _env_str("GIGAAM_HEAD", "e2e"))
    threads: int = field(default_factory=resolve_threads)
    # Batch size for the long-form (VAD segmented) pass.
    fr_batch_size: int = field(default_factory=lambda: _env_int("GIGAAM_FR_BATCH_SIZE", 4))
    vad_batch_size: int = field(default_factory=lambda: _env_int("GIGAAM_VAD_BATCH_SIZE", 32))
    # Files shorter than this skip the VAD pass entirely (seconds).
    short_limit_s: float = field(default_factory=lambda: _env_float("GIGAAM_SHORT_LIMIT", 29.5))
    max_upload_mb: int = field(default_factory=lambda: _env_int("GIGAAM_MAX_UPLOAD_MB", 512))
    max_audio_seconds: float = field(default_factory=lambda: _env_float("GIGAAM_MAX_AUDIO_SECONDS", 14400))
    max_concurrency: int = field(default_factory=lambda: _env_int("GIGAAM_MAX_CONCURRENCY", 1))
    warmup: bool = field(default_factory=lambda: _env_str("GIGAAM_WARMUP", "1") == "1")
    keep_temp: bool = field(default_factory=lambda: _env_str("GIGAAM_KEEP_TEMP", "0") == "1")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def load_settings() -> Settings:
    return Settings()
