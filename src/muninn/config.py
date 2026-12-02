"""Environment-driven settings. No host assumptions: everything comes from env/volumes."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from muninn.auth import Network, parse_trusted_proxies

TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _raw(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None else value.strip()


def _text(name: str, default: str) -> str:
    return _raw(name, default) or default


def _path(name: str, default: str) -> Path:
    return Path(_raw(name, default)).expanduser()


def _float(name: str, default: float) -> float:
    raw = _raw(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _int(name: str, default: int) -> int:
    raw = _raw(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _bool(name: str, default: bool = False) -> bool:
    raw = _raw(name)
    return default if not raw else raw.lower() in TRUE_VALUES


@dataclass(frozen=True)
class Settings:
    """All runtime knobs; defaults are the values documented in .env.example."""

    # storage (в образе MUNINN_DATA_DIR=/data; без env — каталог ./data рядом с запуском)
    data_dir: Path = Path("data")
    models_dir: Path = Path("/opt/muninn/models")

    # web
    host: str = "0.0.0.0"
    port: int = 8090
    max_upload_mb: int = 2048
    # флаг Secure на куках: "" — auto (по X-Forwarded-Proto от trusted-прокси),
    # "1" — всегда, "0" — никогда
    cookie_secure: str = ""
    # сокет-пэры, чьим X-Forwarded-For/Proto верим (MUNINN_TRUSTED_PROXIES,
    # IP/CIDR через запятую); пусто = прямого доступа через прокси нет
    trusted_proxies: tuple[Network, ...] = ()

    # LiteLLM gateway (OpenAI-compatible)
    litellm_url: str = ""
    litellm_api_key: str = ""
    stt_model: str = "STT"
    summary_model: str = "QwenMedium"
    http_timeout_s: float = 180.0
    http_retries: int = 3
    http_retry_backoff_s: float = 2.0
    summary_max_chars: int = 120000
    summary_max_tokens: int = 4000

    # audio / diarization
    sample_rate: int = 16000
    torch_threads: int = 2
    diar_backend: str = "auto"
    vad_threshold: float = 0.5
    vad_min_speech_ms: int = 350
    vad_min_silence_ms: int = 600
    vad_max_speech_s: float = 20.0
    diar_threshold: float = 0.65
    embed_min_s: float = 0.8
    cluster_min_size: int = 4
    merge_gap_s: float = 2.0
    max_chunk_s: float = 25.0
    f0_female_hz: float = 160.0

    # worker
    poll_interval_s: float = 1.0
    progress_write_interval_s: float = 1.0

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            data_dir=_path("MUNINN_DATA_DIR", "data"),
            models_dir=_path("MUNINN_MODELS_DIR", "/opt/muninn/models"),
            host=_text("MUNINN_HOST", "0.0.0.0"),
            port=_int("MUNINN_PORT", 8090),
            max_upload_mb=_int("MUNINN_MAX_UPLOAD_MB", 2048),
            cookie_secure=_raw("MUNINN_COOKIE_SECURE").lower(),
            trusted_proxies=parse_trusted_proxies(_raw("MUNINN_TRUSTED_PROXIES")),
            litellm_url=_raw("LITELLM_URL").rstrip("/"),
            litellm_api_key=_raw("LITELLM_API_KEY"),
            stt_model=_text("STT_MODEL", "STT"),
            summary_model=_text("SUMMARY_MODEL", "QwenMedium"),
            http_timeout_s=_float("MUNINN_HTTP_TIMEOUT_S", 180.0),
            http_retries=_int("MUNINN_HTTP_RETRIES", 3),
            http_retry_backoff_s=_float("MUNINN_HTTP_RETRY_BACKOFF_S", 2.0),
            summary_max_chars=_int("MUNINN_SUMMARY_MAX_CHARS", 120000),
            summary_max_tokens=_int("MUNINN_SUMMARY_MAX_TOKENS", 4000),
            sample_rate=_int("MUNINN_SAMPLE_RATE", 16000),
            torch_threads=_int("MUNINN_TORCH_THREADS", 2),
            diar_backend=_text("MUNINN_DIAR_BACKEND", "auto").lower(),
            vad_threshold=_float("MUNINN_VAD_THRESHOLD", 0.5),
            vad_min_speech_ms=_int("MUNINN_VAD_MIN_SPEECH_MS", 350),
            vad_min_silence_ms=_int("MUNINN_VAD_MIN_SILENCE_MS", 600),
            vad_max_speech_s=_float("MUNINN_VAD_MAX_SPEECH_S", 20.0),
            diar_threshold=_float("MUNINN_DIAR_THRESHOLD", 0.65),
            embed_min_s=_float("MUNINN_EMBED_MIN_S", 0.8),
            cluster_min_size=_int("MUNINN_CLUSTER_MIN_SIZE", 4),
            merge_gap_s=_float("MUNINN_MERGE_GAP_S", 2.0),
            max_chunk_s=_float("MUNINN_MAX_CHUNK_S", 25.0),
            f0_female_hz=_float("MUNINN_F0_FEMALE_HZ", 160.0),
            poll_interval_s=_float("MUNINN_POLL_INTERVAL_S", 1.0),
            progress_write_interval_s=_float("MUNINN_PROGRESS_WRITE_INTERVAL_S", 1.0),
        )

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "muninn.db"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def require_gateway(self) -> None:
        """Fail fast with an actionable message instead of a confusing httpx error."""
        if not self.litellm_url:
            raise RuntimeError("LITELLM_URL is not set (e.g. http://litellm.internal:4000)")
        if not self.litellm_api_key:
            raise RuntimeError("LITELLM_API_KEY is not set")


def load_settings() -> Settings:
    return Settings.from_env()
