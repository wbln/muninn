"""HTTP API: validation, state transitions, artifacts, static pages."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from muninn import stages as st
from muninn.config import Settings
from muninn.db import Database


def test_health_and_status(client: Any, gateway: Any) -> None:
    assert client.get("/api/health").json() == {"status": "ok"}
    status = client.get("/api/status").json()
    assert status["worker_alive"] is False  # no worker process in these tests
    assert status["gateway_configured"] is True
    assert status["stt_available"] is True
    assert status["stt_model"] == "STT"
    assert status["summary_model"] == "QwenMedium"
    assert "STT" in status["gateway_models"]


def test_status_reports_a_broken_stt_alias(client: Any, gateway: Any) -> None:
    gateway.models = ["QwenMedium"]
    status = client.get("/api/status").json()
    assert status["gateway_reachable"] is True
    assert status["stt_available"] is False
    assert status["summary_available"] is True


def test_status_reports_an_unreachable_gateway(tmp_path: Path) -> None:
    """Недоступный гейтвей — это «недоступен», а не «алиаса нет» (порт закрыт)."""
    from fastapi.testclient import TestClient

    from conftest import login, make_user
    from muninn.app import create_app
    from muninn.db import Database

    dead = Settings(
        data_dir=tmp_path / "data",
        litellm_url="http://127.0.0.1:9",
        litellm_api_key="test-key",
        http_timeout_s=1.0,
        http_retries=0,
    )
    db = Database(dead.db_path)
    make_user(db, "owner")
    with TestClient(create_app(dead, db)) as client:
        login(client, "owner")
        status = client.get("/api/status").json()
    assert status["gateway_configured"] is True
    assert status["gateway_reachable"] is False
    assert status["gateway_models"] == []
    assert status["stt_available"] is False
    assert status["summary_available"] is False


def test_static_pages(client: Any, uploaded: dict[str, Any]) -> None:
    index = client.get("/")
    assert index.status_code == 200
    assert "muninn" in index.text
    job_id = uploaded["job"]["id"]
    assert client.get(f"/job/{job_id}").status_code == 200
    assert client.get("/job/nope").status_code == 404


def test_upload_creates_a_queued_job(client: Any, uploaded: dict[str, Any]) -> None:
    job = uploaded["job"]
    assert job["status"] == st.JOB_QUEUED
    assert job["title"] == "встреча команды"
    assert job["filename"] == "встреча команды.wav"
    assert [stage["name"] for stage in uploaded["stages"]] == list(st.STAGES)
    assert all(stage["status"] == st.PENDING for stage in uploaded["stages"])

    listed = client.get("/api/jobs").json()["jobs"]
    assert [item["id"] for item in listed] == [job["id"]]


def test_upload_rejects_unsupported_type(client: Any) -> None:
    response = client.post("/api/jobs", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415
    assert "unsupported file type" in response.json()["detail"]


def test_upload_rejects_empty_file(client: Any) -> None:
    response = client.post("/api/jobs", files={"file": ("empty.wav", b"", "audio/wav")})
    assert response.status_code == 400
    assert client.get("/api/jobs").json()["jobs"] == []


def test_upload_respects_size_limit(tmp_path: Any, gateway: Any, wav_bytes: bytes) -> None:
    from fastapi.testclient import TestClient

    from conftest import login, make_user
    from muninn.app import create_app
    from muninn.db import Database

    settings = Settings(
        data_dir=tmp_path / "data", litellm_url=gateway.url, litellm_api_key="k", max_upload_mb=0
    )
    db = Database(settings.db_path)
    make_user(db, "owner")
    with TestClient(create_app(settings, db)) as test_client:
        login(test_client, "owner")
        response = test_client.post(
            "/api/jobs", files={"file": ("big.wav", wav_bytes, "audio/wav")}
        )
        assert response.status_code == 413
        assert test_client.get("/api/jobs").json()["jobs"] == []


def test_filename_is_sanitized(client: Any) -> None:
    response = client.post(
        "/api/jobs", files={"file": ("../../etc/подоз рный.wav", b"x" * 10, "audio/wav")}
    )
    assert response.status_code == 201
    filename = response.json()["job"]["filename"]
    assert "/" not in filename and ".." not in filename
    assert filename.endswith(".wav")


def test_unknown_job_is_404_everywhere(client: Any) -> None:
    assert client.get("/api/jobs/abc").status_code == 404
    assert client.delete("/api/jobs/abc").status_code == 404
    assert client.post("/api/jobs/abc/retry").status_code == 404
    assert client.post("/api/jobs/abc/cancel").status_code == 404
    assert client.get("/api/jobs/abc/file/transcript.md").status_code == 404


def test_retry_rejects_unknown_stage(client: Any, uploaded: dict[str, Any]) -> None:
    job_id = uploaded["job"]["id"]
    response = client.post(f"/api/jobs/{job_id}/retry", json={"stage": "teleport"})
    assert response.status_code == 400
    assert "unknown stage" in response.json()["detail"]


def test_retry_and_delete_refuse_to_touch_a_running_job(
    client: Any, db: Database, uploaded: dict[str, Any]
) -> None:
    job_id = uploaded["job"]["id"]
    db.set_status(job_id, st.JOB_RUNNING)
    assert client.post(f"/api/jobs/{job_id}/retry").status_code == 409
    assert client.delete(f"/api/jobs/{job_id}").status_code == 409
    assert (
        client.put(
            f"/api/jobs/{job_id}/speakers", json={"speakers": [{"number": 1, "name": "x"}]}
        ).status_code
        == 422
    )


def test_title_edit_requeues_render(client: Any, db: Database, uploaded: dict[str, Any]) -> None:
    job_id = uploaded["job"]["id"]
    db.set_stage(job_id, "render", st.DONE)
    response = client.patch(f"/api/jobs/{job_id}", json={"title": "Планерка 1 декабря"})
    body = response.json()
    assert body["job"]["title"] == "Планерка 1 декабря"
    assert body["job"]["status"] == st.JOB_QUEUED
    assert client.patch(f"/api/jobs/{job_id}", json={"title": "   "}).status_code == 422


def test_speakers_endpoint_validates_numbers(
    client: Any, db: Database, uploaded: dict[str, Any]
) -> None:
    job_id = uploaded["job"]["id"]
    db.upsert_speaker_stats(
        job_id, [{"number": 1, "segments": 3, "minutes": 1.0, "f0": 120.0, "gender": "M"}]
    )
    ok = client.put(
        f"/api/jobs/{job_id}/speakers", json={"speakers": [{"number": 1, "name": "Иван"}]}
    )
    assert ok.status_code == 200
    assert ok.json()["speakers"][0]["label"] == "Иван"
    assert ok.json()["requeued_stages"] == []  # no transcript yet, nothing to regenerate
    bad = client.put(
        f"/api/jobs/{job_id}/speakers", json={"speakers": [{"number": 7, "name": "Кто-то"}]}
    )
    assert bad.status_code == 422


def test_rename_batch_requeues_exactly_once(
    client: Any, db: Database, uploaded: dict[str, Any], settings: Settings
) -> None:
    """Батч из трёх имён — один PUT, ровно один requeue render+summarize."""
    job_id = uploaded["job"]["id"]
    db.upsert_speaker_stats(
        job_id,
        [
            {"number": n, "segments": n, "minutes": 1.0, "f0": 120.0, "gender": "M"}
            for n in (1, 2, 3)
        ],
    )
    (settings.jobs_dir / job_id / "transcript.json").write_text('{"chunks": []}', encoding="utf-8")
    response = client.put(
        f"/api/jobs/{job_id}/speakers",
        json={
            "speakers": [
                {"number": 1, "name": "Анна"},
                {"number": 2, "name": "Борис"},
                {"number": 3, "name": "Вера"},
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["requeued_stages"] == ["render", "summarize"]
    assert body["job"]["status"] == st.JOB_QUEUED
    assert {s["number"]: s["label"] for s in body["speakers"]} == {1: "Анна", 2: "Борис", 3: "Вера"}


def test_repeat_rename_with_same_names_is_idempotent(
    client: Any, db: Database, uploaded: dict[str, Any], settings: Settings
) -> None:
    """Повторный PUT теми же именами во время running не плодит второй пересчёт."""
    job_id = uploaded["job"]["id"]
    db.upsert_speaker_stats(
        job_id, [{"number": 1, "segments": 2, "minutes": 1.0, "f0": 120.0, "gender": "M"}]
    )
    (settings.jobs_dir / job_id / "transcript.json").write_text('{"chunks": []}', encoding="utf-8")
    first = client.put(
        f"/api/jobs/{job_id}/speakers", json={"speakers": [{"number": 1, "name": "Анна"}]}
    )
    assert first.json()["requeued_stages"] == ["render", "summarize"]
    # воркер забрал задачу и прямо сейчас перерисовывает
    db.set_status(job_id, st.JOB_RUNNING)
    db.set_stage(job_id, "render", st.RUNNING)
    second = client.put(
        f"/api/jobs/{job_id}/speakers", json={"speakers": [{"number": 1, "name": "Анна"}]}
    )
    body = second.json()
    assert body["requeued_stages"] == []
    assert body["job"]["status"] == st.JOB_RUNNING
    running = db.get_job(job_id)
    assert running is not None and running.stage_status("render") == st.RUNNING
    # настоящее переименование по-прежнему ставит задачу в очередь
    third = client.put(
        f"/api/jobs/{job_id}/speakers", json={"speakers": [{"number": 1, "name": "Анна Петровна"}]}
    )
    assert third.json()["requeued_stages"] == ["render", "summarize"]


def test_speaker_inputs_survive_polling(client: Any) -> None:
    """Фоновый polling не должен затирать введённые имена и снимать фокус:
    таблица пересобирается только при смене набора спикеров, черновики
    сохраняются, фокус и курсор возвращаются. Тест держит маркеры реализации —
    без них UI-правка уезжает молча (функционально проверено Playwright)."""
    script = client.get("/static/job.js").text
    assert "setSelectionRange" in script, "нет восстановления курсора после пересборки"
    assert "speakerDrafts" in script, "нет защиты несохранённых имён от перерисовки"
    assert "speakersStructure" in script, "таблица не должна пересобираться на каждый опрос"


def test_settings_roundtrip_overrides_env(client: Any, gateway: Any) -> None:
    """env — дефолты, config (meta) их переопределяет; null возвращает на env."""
    initial = client.get("/api/settings").json()
    assert initial["stt_model"] == "STT"
    assert initial["summary_model"] == "QwenMedium"
    assert initial["gateway_models"] == ["STT", "QwenMedium"]
    assert initial["gateway_reachable"] is True

    updated = client.put("/api/settings", json={"stt_model": "gigaam-v4"}).json()
    assert updated["stt_model"] == "gigaam-v4"
    assert updated["summary_model"] == "QwenMedium"  # second key untouched
    status = client.get("/api/status").json()
    assert status["stt_model"] == "gigaam-v4"
    assert status["stt_available"] is False  # its own status must show the override

    reset = client.put("/api/settings", json={"stt_model": None}).json()
    assert reset["stt_model"] == "STT"


def test_settings_visible_when_gateway_unreachable(tmp_path: Any, gateway: Any) -> None:
    """Мёртвый гейтвей — пустой список, но сохранённые значения видны."""
    from fastapi.testclient import TestClient

    from conftest import login, make_user
    from muninn.app import create_app
    from muninn.config import Settings
    from muninn.db import Database

    data = tmp_path / "data"
    db = Database(data / "muninn.db")
    make_user(db, "owner")
    live = Settings(data_dir=data, litellm_url=gateway.url, litellm_api_key="k")
    with TestClient(create_app(live, db)) as live_client:
        login(live_client, "owner")
        live_client.put(
            "/api/settings", json={"stt_model": "МояSTТ", "summary_model": "МояСаммари"}
        )
    dead = Settings(
        data_dir=data,
        litellm_url="http://127.0.0.1:9",
        litellm_api_key="k",
        http_timeout_s=1.0,
        http_retries=0,
    )
    with TestClient(create_app(dead, db)) as dead_client:
        login(dead_client, "owner")
        saved = dead_client.get("/api/settings").json()
    assert saved["gateway_reachable"] is False
    assert saved["gateway_models"] == []
    assert saved["stt_model"] == "МояSTТ"
    assert saved["summary_model"] == "МояСаммари"


def test_upload_with_description(client: Any, wav_bytes: bytes) -> None:
    response = client.post(
        "/api/jobs",
        files={"file": ("встреча.wav", wav_bytes, "audio/wav")},
        data={"description": "Планёрка лидов, обсуждаем релиз"},
    )
    assert response.status_code == 201
    assert response.json()["job"]["description"] == "Планёрка лидов, обсуждаем релиз"
    too_long = client.post(
        "/api/jobs",
        files={"file": ("встреча.wav", wav_bytes, "audio/wav")},
        data={"description": "x" * 501},
    )
    assert too_long.status_code == 400
    assert "500" in too_long.json()["detail"]


def test_description_edit_validation(client: Any, uploaded: dict[str, Any]) -> None:
    job_id = uploaded["job"]["id"]
    assert client.put(f"/api/jobs/{job_id}", json={}).status_code == 422
    assert client.put(f"/api/jobs/{job_id}", json={"title": "   "}).status_code == 422
    assert client.put(f"/api/jobs/{job_id}", json={"description": "x" * 501}).status_code == 422


def test_settings_panel_markup(client: Any) -> None:
    """Панель настроек и поля описания — контракт разметки (как остальные UI-тесты)."""
    index_html = client.get("/static/index.html").text
    assert 'id="stt-select"' in index_html and 'id="summary-select"' in index_html
    # описание живёт только на странице задачи — в загрузке его больше нет
    assert 'id="description"' not in index_html
    index_js = client.get("/static/index.js").text
    assert "/api/settings" in index_js
    assert '"description"' not in index_js, "index.js не должен отправлять описание"
    job_html = client.get("/static/job.html").text
    assert 'id="description"' in job_html and 'id="save-description"' in job_html


def test_artifact_download(
    client: Any, db: Database, uploaded: dict[str, Any], settings: Settings
) -> None:
    job_id = uploaded["job"]["id"]
    paths = settings.jobs_dir / job_id
    assert client.get(f"/api/jobs/{job_id}/file/transcript.md").status_code == 404
    assert client.get(f"/api/jobs/{job_id}/file/../../muninn.db").status_code in (400, 404)
    (paths / "transcript.md").write_text("# готово\n", encoding="utf-8")
    response = client.get(f"/api/jobs/{job_id}/file/transcript.md")
    assert response.status_code == 200
    assert response.text.strip() == "# готово"


def test_transcript_section_is_collapsible(client: Any) -> None:
    """Владелец просил сворачивать транскрипт: кнопка с aria-expanded и память состояния.

    Тест держит контракт разметки — без него UI-правка уезжает молча.
    """
    html = client.get("/static/job.html").text
    assert 'aria-expanded="true"' in html, "кнопка сворачивания без aria-expanded"
    assert 'aria-controls="transcript-body"' in html
    assert 'id="transcript-collapsed"' in html, "нет строки-саммари для свёрнутого состояния"
    script = client.get("/static/job.js").text
    assert "muninn.transcript.collapsed" in script, "состояние не хранится в localStorage"
    assert "localStorage" in script


def test_delete_removes_the_job_and_its_directory(
    client: Any, settings: Settings, uploaded: dict[str, Any]
) -> None:
    job_id = uploaded["job"]["id"]
    assert client.delete(f"/api/jobs/{job_id}").json()["status"] == "deleted"
    assert not (settings.jobs_dir / job_id).exists()
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


SLOGAN = "транскрибация → диаризация → саммари"
OLD_SLOGAN = "запись встречи → транскрипт с диаризацией → саммари"


def test_header_is_two_rows_and_the_slogan_is_not_on_the_job_page(client: Any) -> None:
    """Шапка: слева muninn, справа юзер и «выйти»; бейджи — второй строкой.

    Указание владельца на обеих страницах: индикаторы уходят с правого края на
    вторую строку слева, юзер с «выйти» — к правому краю первой строки. Порядок
    блоков глазами не проверяется и уезжает обратно молча, поэтому он контракт.

    Слоган остаётся только там, где он объясняет, что за сервис: на index и на
    логине. На странице задачи он убран по указанию владельца — там и так
    название встречи, бейджи и стадии, и строка «транскрибация → диаризация →
    саммари» только перегружает шапку.
    """
    for page, wants_slogan in (("index.html", True), ("job.html", False)):
        html = client.get(f"/static/{page}").text
        header = re.search(r"<header[^>]*>(.*?)</header>", html, re.S)
        assert header, f"{page}: нет шапки"
        rows = header.group(1).split('<div class="top-row">')
        assert len(rows) == 3, f"{page}: шапка не из двух строк"
        title_row, badge_row = rows[1], rows[2]
        # строка 1: название, справа юзер с «выйти»
        assert "<h1>muninn</h1>" in title_row, f"{page}: заголовок не в первой строке"
        assert 'id="whoami"' in title_row, f"{page}: юзер и «выйти» не в первой строке"
        assert 'id="badges"' not in title_row, f"{page}: бейджи остались в первой строке"
        if wants_slogan:
            assert SLOGAN in title_row, f"{page}: слоган не в первой строке шапки"
            assert (
                title_row.index("muninn</h1>")
                < title_row.index(SLOGAN)
                < title_row.index('id="whoami"')
            ), f"{page}: нарушен порядок «muninn → слоган → юзер»"
        else:
            assert SLOGAN not in html, f"{page}: слоган в шапке задачи — там он лишний"
        # строка 2: только бейджи
        assert 'id="badges"' in badge_row, f"{page}: бейджи не второй строкой"
        assert 'id="whoami"' not in badge_row, f"{page}: юзер уехал к бейджам"
        assert OLD_SLOGAN not in html, f"{page}: старый слоган не убран"

    # слоган поправлен и на логине: карточка своя, шапки там нет
    login_html = client.get("/static/login.html").text
    assert SLOGAN in login_html, "на логине слоган потерялся"
    assert OLD_SLOGAN not in login_html, "на логине старый слоган не убран"

    # два ряда держат не div-ы, а CSS: без колонки строки слипаются в одну линию
    css = client.get("/static/style.css").text
    body = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    rules = [(sel.strip(), decls) for sel, decls in re.findall(r"([^{}]+)\{([^{}]*)\}", body)]

    def declarations(selector: str) -> str:
        return " ".join(decls for sel, decls in rules if sel == selector)

    assert "flex-direction: column" in declarations("header.top"), (
        "header.top не колонка — вторая строка шапки поедет в первую"
    )
    assert "flex-wrap: wrap" in declarations("header.top .top-row"), (
        "строка шапки не переносится — на узком экране её распрёт"
    )
    assert "margin-left: auto" in declarations(".whoami"), (
        "юзер с «выйти» не прижаты к правому краю"
    )

    # id бейджей и юзера — те же: loadStatus/loadWhoami в shared.js их наполняют
    for script in ("index.js", "job.js"):
        source = client.get(f"/static/{script}").text
        assert 'getElementById("badges")' in source, f"{script}: потерял контейнер бейджей"
        assert 'getElementById("whoami")' in source, f"{script}: потерял контейнер юзера"
