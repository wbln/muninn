#!/usr/bin/env python3
"""Локальная проверка без Docker: фейковый гейтвей + web + worker + синтетическая встреча.

Нужен, чтобы проверить сборку на хосте, где нет Docker (или алиас STT на гейтвее
сломан). Реальный гейтвей не трогается: ответы OpenAI-формата отдаёт локальный
сервер из этого файла.

    python scripts/dev_smoke.py --data-dir ./data --keep
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from fake_gateway import STATE, FakeGatewayHandler, ThreadedHTTPServer  # noqa: E402
from synth import two_voice_wav  # noqa: E402

DEV_ACCESS = "qwerty0987"


def get_json(url: str, headers: dict[str, str] | None = None) -> dict:
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def post_file(url: str, path: Path, filename: str, headers: dict[str, str]) -> dict:
    boundary = uuid.uuid4().hex
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="{filename}"\r\nContent-Type: audio/wav\r\n\r\n'
        ).encode()
        + path.read_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            **headers,
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def login(base: str) -> dict[str, str]:
    """Дымовой прогон — от имени технического юзера smoke: API теперь под сессией."""
    creds = {"username": "smoke", "password": DEV_ACCESS}
    request = urllib.request.Request(
        f"{base}/api/login",
        data=json.dumps(creds).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.headers.get_all("Set-Cookie") or []
    cookies = "; ".join(c.split(";", 1)[0] for c in raw)
    csrf = next(
        (c.split("=", 1)[1].split(";", 1)[0] for c in raw if c.startswith("muninn_csrf=")), ""
    )
    return {"Cookie": cookies, "X-CSRF-Token": csrf}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", default="./data", help="каталог данных (как /data в контейнере)"
    )
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--models-dir", default="/opt/muninn/models")
    parser.add_argument("--timeout", type=int, default=600, help="сколько ждать готовности задачи")
    parser.add_argument(
        "--file",
        default=None,
        help="реальная запись (mp4/m4a/mp3/wav); без неё — синтетика и фейковый диаризатор",
    )
    parser.add_argument("--keep", action="store_true", help="не гасить сервисы после проверки")
    args = parser.parse_args()

    work = Path(args.data_dir).resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    from muninn import auth as muninn_auth
    from muninn.db import Database as MuninnDatabase

    MuninnDatabase(work / "muninn.db").create_user(
        "smoke", muninn_auth.hash_password(DEV_ACCESS), True
    )

    server = ThreadedHTTPServer(("127.0.0.1", 0), FakeGatewayHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    gateway = f"http://127.0.0.1:{server.server_port}"
    print("фейковый гейтвей:", gateway, flush=True)

    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "LITELLM_URL": gateway,
        "LITELLM_API_KEY": "dev-smoke",
        "MUNINN_DATA_DIR": str(work),
        "MUNINN_MODELS_DIR": args.models_dir,
        "MUNINN_PORT": str(args.port),
        # silero не считает синтетический тон речью, поэтому без живой записи
        # диаризацию считает встроенный сегментатор (muninn/pipeline/fake_diar.py)
        "MUNINN_DIAR_BACKEND": "auto" if args.file else "fake",
    }
    if shutil.which("muninn") is None or shutil.which("muninn-worker") is None:
        raise SystemExit("нужно `pip install -e .` — в PATH нет muninn / muninn-worker")

    logs = {}
    procs = []
    try:
        for name, command in (("web", ["muninn"]), ("worker", ["muninn-worker"])):
            logs[name] = (work / f"{name}.log").open("w")
            procs.append(subprocess.Popen(command, env=env, stdout=logs[name], stderr=logs[name]))

        base = f"http://127.0.0.1:{args.port}"
        for _ in range(120):
            try:
                get_json(f"{base}/api/health")
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise SystemExit(f"веб не поднялся, смотри {work}/web.log")
        print("веб:", base, flush=True)
        auth_headers = login(base)

        wav = work / "smoke.wav"
        wav.write_bytes(two_voice_wav(rounds=3))
        created = post_file(f"{base}/api/jobs", wav, "планёрка декабря.wav", auth_headers)
        job_id = created["job"]["id"]
        print("задача:", job_id, "→", f"{base}/job/{job_id}", flush=True)

        deadline = time.time() + args.timeout
        last = ""
        detail: dict = {}
        while time.time() < deadline:
            detail = get_json(f"{base}/api/jobs/{job_id}", auth_headers)
            line = (
                f"{detail['job']['status']} / {detail['job']['stage']} "
                f"{(detail['job']['progress'] or 0):.0%}"
            )
            if line != last:
                print("  ", line, flush=True)
                last = line
            if detail["job"]["status"] in ("done", "failed"):
                break
            time.sleep(1)

        print("итог:", detail["job"]["status"], detail["job"].get("error") or "", flush=True)
        print("вызовов STT:", STATE["stt"], ", саммари:", STATE["chat"], flush=True)
        print("артефакты:", sorted(p.name for p in (work / "jobs" / job_id).iterdir()), flush=True)
        if args.keep:
            print("сервисы оставлены запущенными (Ctrl+C чтобы остановить)", flush=True)
            while True:
                time.sleep(3600)
        return 0 if detail["job"]["status"] == "done" else 1
    finally:
        for process in procs:
            process.terminate()
        server.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
