#!/usr/bin/env python3
"""Заглушка LiteLLM-гейтвея: те же маршруты и форма ответов, без моделей.

Нужна для приёмки на хосте, где алиас `STT` сломан или вообще нет гейтвея:
сервис работает по контракту, а ответы выдают этот скрипт. Никаких секретов,
ничего наружу не ходит — слушает локальный порт.

    python3 scripts/fake_gateway.py --port 8123
"""

from __future__ import annotations

import argparse
import contextlib
import json
import socketserver
from http.server import BaseHTTPRequestHandler, HTTPServer

STATE = {"stt": 0, "chat": 0}


class FakeGatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _send(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self._send({"object": "list", "data": [{"id": "STT"}, {"id": "QwenMedium"}]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("content-length", "0")))
        if self.path == "/v1/audio/transcriptions":
            STATE["stt"] += 1
            self._send({"text": f"Это реплика номер {STATE['stt']} тестовой встречи."})
        elif self.path == "/v1/chat/completions":
            STATE["chat"] += 1
            self._send({"choices": [{"message": {"role": "assistant", "content": _summary(raw)}}]})
        else:
            self._send({"error": "not found"}, 404)


def _summary(raw: bytes) -> str:
    """Саммари по форме как у модели: заголовок, новости, таблица задач."""
    try:
        payload = json.loads(raw or b"{}")
        user = payload["messages"][-1]["content"]
    except Exception:
        user = ""
    lines = user.splitlines()
    names = sorted(
        {
            line.split("] ", 1)[1].split(":")[0]
            for line in lines[1:]
            if line.startswith("[") and ": " in line
        }
    )
    return (
        "# Саммари\n\n"
        + (lines[0] if lines else "Встреча")
        + "\n\n## Новости\n\n- запись обработана замоканным STT\n\n"
        "## Задачи\n\n| Кто | Что | Срок |\n| --- | --- | --- |\n| "
        + ", ".join(names or ["не назначен"])
        + " | разобрать запись | сегодня |\n"
    )


class ThreadedHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()
    server = ThreadedHTTPServer((args.host, args.port), FakeGatewayHandler)
    print(
        f"фейковый гейтвей: http://{args.host}:{args.port}/v1 (Ctrl+C чтобы остановить)", flush=True
    )
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
