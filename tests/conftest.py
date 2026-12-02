"""Shared fixtures: temp data dir, a fake LiteLLM gateway, synthetic two-voice audio."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from muninn import auth
from muninn.app import create_app
from muninn.config import Settings
from muninn.db import Database

TEST_PW = "qwerty0987"


def make_user(db: Database, username: str, admin: bool = True):
    """Юзер в обход CLI (CLI свои тесты проходят через muninn.manage)."""
    return db.create_user(username, auth.hash_password(TEST_PW), admin)


WRONG_PW = "qwerty9999"


def login(client: Any, username: str, secret: str = TEST_PW) -> Any:
    """Логин как браузер: после успешного входа csrf-куку кладём в заголовок —
    double-submit TestClient, в отличие от fetch, сам не делает."""
    response = client.post("/api/login", json={"username": username, "password": secret})
    assert response.status_code == 200, response.text
    client.headers["X-CSRF-Token"] = client.cookies.get("muninn_csrf") or ""
    return response


# ---------------------------------------------------------------- audio synth


def tone(seconds: float, sample_rate: int, f0: float) -> np.ndarray:
    """Speech-ish voiced burst: harmonic stack + syllable-rate amplitude modulation."""
    samples = int(seconds * sample_rate)
    t = np.arange(samples) / sample_rate
    wave = np.zeros(samples)
    for harmonic in range(1, 12):
        wave += np.sin(2 * np.pi * f0 * harmonic * t + harmonic) / (harmonic**1.6)
    syllables = 0.65 + 0.35 * np.sin(2 * np.pi * 3.5 * t)
    ramp = min(samples // 8, 1600)
    envelope = np.ones(samples)
    envelope[:ramp] = np.linspace(0, 1, ramp)
    envelope[-ramp:] = np.linspace(1, 0, ramp)
    signal = wave * syllables * envelope
    peak = float(np.max(np.abs(signal))) or 1.0
    return (signal / peak * 0.6 * 32767).astype(np.int16)


def two_voice_wav(sample_rate: int = 16000, rounds: int = 4) -> bytes:
    """Alternating low (110 Hz) and high (230 Hz) voices with pauses between them."""
    from muninn.pipeline import audio

    frames: list[np.ndarray] = []
    silence = np.zeros(int(0.7 * sample_rate), dtype=np.int16)
    for index in range(rounds * 2):
        frequency = 110.0 if index % 2 == 0 else 230.0
        frames.append(tone(2.4, sample_rate, frequency))
        frames.append(silence)
    return audio.wav_bytes(np.concatenate(frames), sample_rate)


# ------------------------------------------------------------- fake gateway

SUMMARY_REPLY = "# Саммари\n\n{header}\n\n## Новости\n\n- тестовая запись обработана\n"


@dataclass
class FakeGateway:
    """Stand-in for the LiteLLM gateway: same routes, same reply shapes."""

    url: str
    calls: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: {"stt": [], "chat": []})
    requests: int = 0
    fail_next: int = 0
    models: list[str] = field(default_factory=lambda: ["STT", "QwenMedium"])
    # models the /audio/transcriptions route rejects with 400 (chat model picked as STT)
    stt_reject: set[str] = field(default_factory=set)
    _server: ThreadingHTTPServer | None = None
    _thread: threading.Thread | None = None

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # -- handlers -----------------------------------------------------------

    def handle_stt(self, headers: dict[str, str], body: bytes) -> tuple[dict[str, Any], int]:
        parts = _parse_multipart(headers.get("content-type", ""), body)
        model = parts.get("model", b"").decode()
        self.calls["stt"].append(
            {
                "model": model,
                "audio_bytes": len(parts.get("file", b"")),
                "auth": headers.get("authorization", ""),
            }
        )
        if model in self.stt_reject:
            return (
                {
                    "error": {
                        "message": f"Unsupported {model} for /audio/transcriptions. "
                        "Use an ASR model.",
                        "type": "invalid_request_error",
                    }
                },
                400,
            )
        index = len(self.calls["stt"])
        return {"text": f"Реплика {index} про тестовую встречу."}, 200

    def handle_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls["chat"].append(payload)
        first_user = next(
            (m["content"] for m in payload.get("messages", []) if m.get("role") == "user"), ""
        )
        header = first_user.splitlines()[0] if first_user else ""
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": SUMMARY_REPLY.format(header=header),
                    }
                }
            ]
        }


def _parse_multipart(content_type: str, body: bytes) -> dict[str, bytes]:
    if not content_type:
        return {}
    head = f"Content-Type: {content_type}\r\n\r\n".encode()
    message = BytesParser(policy=email_policy).parsebytes(head + body)
    parts: dict[str, bytes] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            parts[str(name)] = part.get_payload(decode=True) or b""
    return parts


@pytest.fixture
def gateway() -> Any:
    holder: dict[str, FakeGateway] = {}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:  # silence the test server
            pass

        def _reply(self, payload: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _fail_if_asked(self) -> bool:
            if holder["gw"].fail_next > 0:
                holder["gw"].fail_next -= 1
                self._reply({"error": "gateway is grumpy"}, 500)
                return True
            return False

        def do_GET(self) -> None:
            holder["gw"].requests += 1
            if self.path == "/v1/models":
                self._reply(
                    {"object": "list", "data": [{"id": name} for name in holder["gw"].models]}
                )
            else:
                self._reply({"error": "not found"}, 404)

        def do_POST(self) -> None:
            holder["gw"].requests += 1
            length = int(self.headers.get("content-length", "0"))
            body = self.rfile.read(length)
            headers = {key.lower(): value for key, value in self.headers.items()}
            if self._fail_if_asked():
                return
            if self.path == "/v1/audio/transcriptions":
                reply, code = holder["gw"].handle_stt(headers, body)
                self._reply(reply, code)
            elif self.path == "/v1/chat/completions":
                self._reply(holder["gw"].handle_chat(json.loads(body or "{}")))
            else:
                self._reply({"error": "not found"}, 404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    gateway_object = FakeGateway(url=f"http://127.0.0.1:{server.server_port}")
    gateway_object._server = server
    gateway_object._thread = thread
    holder["gw"] = gateway_object
    try:
        yield gateway_object
    finally:
        gateway_object.stop()


# ------------------------------------------------------------------- settings


@pytest.fixture
def settings(tmp_path: Path, gateway: FakeGateway) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        litellm_url=gateway.url,
        litellm_api_key="test-key",
        http_timeout_s=10.0,
        http_retries=2,
        http_retry_backoff_s=0.0,
        poll_interval_s=0.05,
        progress_write_interval_s=0.0,
    )


@pytest.fixture
def db(settings: Settings) -> Database:
    return Database(settings.db_path)


@pytest.fixture
def users(db: Database) -> dict[str, Any]:
    """Два юзера на всю приёмку: админ owner и обычный guest."""
    return {
        "owner": make_user(db, "owner", admin=True),
        "guest": make_user(db, "guest", admin=False),
    }


@pytest.fixture
def client(settings: Settings, db: Database, users: dict[str, Any]) -> Any:
    """Основной клиент — сессия админа owner (существующие тесты пишут от его лица)."""
    from fastapi.testclient import TestClient

    with TestClient(create_app(settings, db)) as test_client:
        login(test_client, "owner")
        yield test_client


@pytest.fixture
def client2(settings: Settings, db: Database, users: dict[str, Any]) -> Any:
    """Вторая сессия на той же БД: обычный юзер guest (не админ)."""
    from fastapi.testclient import TestClient

    with TestClient(create_app(settings, db)) as test_client:
        login(test_client, "guest")
        yield test_client


@pytest.fixture
def wav_bytes() -> bytes:
    return two_voice_wav()


@pytest.fixture
def uploaded(client: Any, wav_bytes: bytes) -> dict[str, Any]:
    response = client.post(
        "/api/jobs", files={"file": ("встреча команды.wav", wav_bytes, "audio/wav")}
    )
    assert response.status_code == 201, response.text
    return response.json()
