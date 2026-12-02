"""Авторизация: логин/логаут, флаги cookie, rate-limit, изоляция владельцев, CSRF.

Контракт приёмки: 401 при неверном входе всегда одной формулировкой; лок после
5 неудач; чужая задача отвечает 404 (не 403); настройки — только admin; первый
create-user --admin забирает задачи без владельца.
"""

from __future__ import annotations

import re
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from conftest import TEST_PW, WRONG_PW, login, make_user
from muninn import auth
from muninn.app import create_app
from muninn.config import Settings
from muninn.db import Database
from muninn.manage import change_password, create_user


def _session_cookie(response: Any) -> str:
    return next(
        c for c in response.headers.get_list("set-cookie") if c.startswith("muninn_session=")
    )


# ------------------------------------------------------------------ пароли


def test_password_hash_roundtrip() -> None:
    stored = auth.hash_password("s3cret-long-pass")
    assert stored.startswith(("$argon2id$", "$scrypt$"))
    assert "s3cret-long-pass" not in stored
    assert auth.verify_password("s3cret-long-pass", stored)
    assert not auth.verify_password("другой пароль", stored)
    assert not auth.verify_password("s3cret-long-pass", "какая-то строка")
    assert not auth.verify_password("что угодно", "")


def test_token_hash_is_stable_and_not_the_token() -> None:
    token = auth.new_session_token()
    assert len(token) == 64 and token != auth.hash_token(token)
    assert auth.hash_token(token) == auth.hash_token(token)


# ------------------------------------------------------------------- логин


def test_login_sets_session_and_csrf_cookies(settings: Settings, db: Database) -> None:
    make_user(db, "owner")
    with TestClient(create_app(settings, db)) as c:
        response = c.post("/api/login", json={"username": "owner", "password": TEST_PW})
        assert response.status_code == 200
        assert response.json() == {"username": "owner", "is_admin": True}
        session_cookie = _session_cookie(response)
        csrf_cookie = next(
            c for c in response.headers.get_list("set-cookie") if c.startswith("muninn_csrf=")
        )
        assert "HttpOnly" in session_cookie and "SameSite=lax" in session_cookie
        assert "Secure" not in session_cookie  # голый http без X-Forwarded-Proto
        assert "HttpOnly" not in csrf_cookie  # его читает JS (double-submit)


def test_login_secure_cookie_when_edge_says_https(settings: Settings, db: Database) -> None:
    """X-Forwarded-Proto: https даёт Secure, только когда пэр — доверенный прокси."""
    make_user(db, "owner")
    proxied = replace(settings, trusted_proxies=("10.0.0.1",))
    with TestClient(create_app(proxied, db), client=("10.0.0.1", 40000)) as c:
        response = c.post(
            "/api/login",
            json={"username": "owner", "password": TEST_PW},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert "Secure" in _session_cookie(response)


def test_login_cookie_secure_env_forces_flag(tmp_path: Any, gateway: Any) -> None:
    """MUNINN_COOKIE_SECURE=1 — Secure даже без X-Forwarded-Proto (на всякий случай)."""
    settings = Settings(
        data_dir=tmp_path / "data",
        litellm_url=gateway.url,
        litellm_api_key="k",
        cookie_secure="1",
    )
    db = Database(settings.db_path)
    make_user(db, "owner")
    with TestClient(create_app(settings, db)) as c:
        response = c.post("/api/login", json={"username": "owner", "password": TEST_PW})
        assert "Secure" in _session_cookie(response)


def test_login_failure_is_indistinguishable(settings: Settings, db: Database) -> None:
    make_user(db, "owner")
    with TestClient(create_app(settings, db)) as c:
        wrong_password = c.post("/api/login", json={"username": "owner", "password": WRONG_PW})
        ghost = c.post("/api/login", json={"username": "ghost", "password": WRONG_PW})
        assert wrong_password.status_code == ghost.status_code == 401
        assert wrong_password.json() == ghost.json() == {"detail": "неверное имя или пароль"}


def test_login_locks_after_five_failures(settings: Settings, db: Database) -> None:
    make_user(db, "owner")
    make_user(db, "other")
    with TestClient(create_app(settings, db)) as c:
        for _ in range(5):
            bad = c.post("/api/login", json={"username": "owner", "password": WRONG_PW})
            assert bad.status_code == 401
        locked = c.post("/api/login", json={"username": "owner", "password": TEST_PW})
        assert locked.status_code == 429
        assert "мин" in locked.json()["detail"]
        # лок точечный: (IP, username) — другой юзер с того же IP проходит
        ok = c.post("/api/login", json={"username": "other", "password": TEST_PW})
        assert ok.status_code == 200


# --------------------------------------------- спуфинг X-Forwarded-For (M1)


def test_login_lock_survives_xff_rotation_from_untrusted_peer(
    settings: Settings, db: Database
) -> None:
    """Регресс на атаку из пентеста: ротация XFF с недоверенного пэра игнорируется —
    лок наступает на 6-м фейле, сколько бы новых «IP» атакующий ни подставлял."""
    make_user(db, "owner")
    with TestClient(create_app(settings, db)) as c:
        for i in range(5):
            bad = c.post(
                "/api/login",
                json={"username": "owner", "password": WRONG_PW},
                headers={"X-Forwarded-For": f"10.9.{i}.1"},
            )
            assert bad.status_code == 401
        locked = c.post(
            "/api/login",
            json={"username": "owner", "password": TEST_PW},
            headers={"X-Forwarded-For": "10.9.99.1"},
        )
        assert locked.status_code == 429


def test_client_ip_from_trusted_proxy_takes_last_hop() -> None:
    """nginx дописывает реальный адрес в КОНЕЦ списка: «spoofed, real» → real."""
    request = SimpleNamespace(
        headers={"x-forwarded-for": "1.2.3.4, spoofed, 203.0.113.9"},
        client=SimpleNamespace(host="10.0.0.1", port=40000),
    )
    assert auth.client_ip(request, ("10.0.0.0/24",)) == "203.0.113.9"
    # недоверенный пэр — сокет-адрес, а не подставные hop'ы
    assert auth.client_ip(request, ()) == "10.0.0.1"
    assert auth.client_ip(request, ("192.168.1.1",)) == "10.0.0.1"
    # доверенный прокси без XFF — снова сокет-адрес
    bare = SimpleNamespace(headers={}, client=SimpleNamespace(host="10.0.0.1", port=40000))
    assert auth.client_ip(bare, ("10.0.0.1",)) == "10.0.0.1"


def test_login_behind_trusted_proxy_locks_real_ip(settings: Settings, db: Database) -> None:
    """За доверенным прокси лок ключуется по последнему hop: ротация первого hop
    лок не обходит, а другой реальный клиент за тем же прокси не залочен."""
    make_user(db, "owner")
    proxied = replace(settings, trusted_proxies=("10.0.0.1",))
    with TestClient(create_app(proxied, db), client=("10.0.0.1", 40000)) as c:
        for i in range(5):
            bad = c.post(
                "/api/login",
                json={"username": "owner", "password": WRONG_PW},
                headers={"X-Forwarded-For": f"198.51.100.{i}, 203.0.113.7"},
            )
            assert bad.status_code == 401
        locked = c.post(
            "/api/login",
            json={"username": "owner", "password": TEST_PW},
            headers={"X-Forwarded-For": "198.51.100.99, 203.0.113.7"},
        )
        assert locked.status_code == 429
        ok = c.post(
            "/api/login",
            json={"username": "owner", "password": TEST_PW},
            headers={"X-Forwarded-For": "198.51.100.5, 203.0.113.8"},
        )
        assert ok.status_code == 200


def test_xff_from_untrusted_peer_cannot_lock_another_ip(settings: Settings, db: Database) -> None:
    """Встречная атака: залочить чужой IP, подсунув его в XFF, не выходит —
    фейлы копятся на сокете атакующего, а «жертва» входит свободно."""
    make_user(db, "victim")
    with TestClient(create_app(settings, db)) as attacker:
        for _ in range(5):
            response = attacker.post(
                "/api/login",
                json={"username": "victim", "password": WRONG_PW},
                headers={"X-Forwarded-For": "203.0.113.200"},
            )
            assert response.status_code == 401
    with TestClient(create_app(settings, db), client=("203.0.113.200", 55555)) as victim:
        assert (
            victim.post("/api/login", json={"username": "victim", "password": TEST_PW}).status_code
            == 200
        )


def test_xfp_from_untrusted_peer_does_not_set_secure(settings: Settings, db: Database) -> None:
    """X-Forwarded-Proto: https от недоверенного пэра Secure не включает — он спуфится."""
    make_user(db, "owner")
    with TestClient(create_app(settings, db)) as c:
        response = c.post(
            "/api/login",
            json={"username": "owner", "password": TEST_PW},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert response.status_code == 200
        assert "Secure" not in _session_cookie(response)


def test_trusted_proxies_parsing() -> None:
    assert auth.parse_trusted_proxies("") == ()
    assert auth.parse_trusted_proxies(None) == ()
    nets = auth.parse_trusted_proxies(" 10.0.0.1, 192.168.0.0/16 ,")
    assert [str(net) for net in nets] == ["10.0.0.1/32", "192.168.0.0/16"]
    with pytest.raises(ValueError):
        auth.parse_trusted_proxies("10.0.0.")


def test_settings_from_env_reads_trusted_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUNINN_TRUSTED_PROXIES", "10.0.0.1, 192.168.5.0/24")
    assert [str(net) for net in Settings.from_env().trusted_proxies] == [
        "10.0.0.1/32",
        "192.168.5.0/24",
    ]
    monkeypatch.setenv("MUNINN_TRUSTED_PROXIES", "")
    assert Settings.from_env().trusted_proxies == ()
    monkeypatch.setenv("MUNINN_TRUSTED_PROXIES", "не-прокси")
    with pytest.raises(ValueError):
        Settings.from_env()


# -------------------------------------------------------------- сессия, CSRF


def test_api_requires_session(settings: Settings, db: Database) -> None:
    with TestClient(create_app(settings, db)) as c:
        assert c.get("/api/health").status_code == 200  # исключение из правила
        for path in ("/api/jobs", "/api/status", "/api/me", "/api/settings"):
            response = c.get(path)
            assert response.status_code == 401, path
            assert response.json() == {"detail": "необходима авторизация"}


def test_pages_redirect_to_login_without_session(settings: Settings, db: Database) -> None:
    with TestClient(create_app(settings, db)) as c:
        for path in ("/", "/job/какой-то"):
            response = c.get(path, follow_redirects=False)
            assert response.status_code == 302
            assert response.headers["location"] == "/login"
        login_page = c.get("/login")
        assert login_page.status_code == 200
        assert "muninn" in login_page.text


def test_me_and_logout(client: Any) -> None:
    assert client.get("/api/me").json() == {"username": "owner", "is_admin": True}
    assert client.post("/api/logout").status_code == 200
    assert client.get("/api/me").status_code == 401


def test_write_without_csrf_header_is_403(
    settings: Settings, db: Database, wav_bytes: bytes
) -> None:
    make_user(db, "owner")
    with TestClient(create_app(settings, db)) as c:
        c.post("/api/login", json={"username": "owner", "password": TEST_PW})
        # кука есть, заголовка нет — curl без api() так и пришлёт
        upload = c.post("/api/jobs", files={"file": ("a.wav", wav_bytes, "audio/wav")})
        assert upload.status_code == 403
        c.headers["X-CSRF-Token"] = c.cookies.get("muninn_csrf") or ""
        ok = c.post("/api/jobs", files={"file": ("a.wav", wav_bytes, "audio/wav")})
        assert ok.status_code == 201
        # заголовок не из куки — тоже отказ
        c.headers["X-CSRF-Token"] = "forged-value"
        assert c.delete("/api/jobs/любой").status_code == 403


def test_passwd_revokes_sessions(settings: Settings, db: Database) -> None:
    make_user(db, "owner")
    with TestClient(create_app(settings, db)) as c:
        login(c, "owner")
        assert c.get("/api/me").status_code == 200
        change_password(db, "owner", "новый-длинный-пароль")
        assert c.get("/api/me").status_code == 401  # старая сессия мертва
        stale = c.post("/api/login", json={"username": "owner", "password": TEST_PW})
        assert stale.status_code == 401  # старый пароль больше не действителен


# ------------------------------------------------------- изоляция владельцев


def test_guest_cannot_touch_owners_job(client: Any, client2: Any, uploaded: dict[str, Any]) -> None:
    job_id = uploaded["job"]["id"]
    assert client2.get("/api/jobs").json()["jobs"] == []
    assert client2.get(f"/api/jobs/{job_id}").status_code == 404
    assert client2.get(f"/job/{job_id}").status_code == 404  # и страница тоже
    assert client2.put(f"/api/jobs/{job_id}", json={"title": "хак"}).status_code == 404
    assert client2.put(f"/api/jobs/{job_id}/speakers", json={"speakers": []}).status_code == 404
    assert (
        client2.put(f"/api/jobs/{job_id}/speakers/count", json={"n_speakers": 2}).status_code == 404
    )
    assert client2.post(f"/api/jobs/{job_id}/retry").status_code == 404
    assert client2.post(f"/api/jobs/{job_id}/cancel").status_code == 404
    assert client2.delete(f"/api/jobs/{job_id}").status_code == 404
    assert client2.get(f"/api/jobs/{job_id}/file/transcript.md").status_code == 404
    # задача владельца цела
    assert client.get(f"/api/jobs/{job_id}").status_code == 200


def test_admin_sees_all_jobs_with_owner(client: Any, client2: Any, wav_bytes: bytes) -> None:
    guest_job = client2.post(
        "/api/jobs", files={"file": ("гостевая.wav", wav_bytes, "audio/wav")}
    ).json()["job"]
    assert guest_job["owner"] == "guest"
    listed = client.get("/api/jobs").json()["jobs"]  # admin видит всё
    assert [job["id"] for job in listed] == [guest_job["id"]]
    assert listed[0]["owner"] == "guest"
    # гость видит только свою, админскую задачу ему не показать
    assert [job["id"] for job in client2.get("/api/jobs").json()["jobs"]] == [guest_job["id"]]


def test_settings_are_admin_only(client2: Any) -> None:
    assert client2.get("/api/settings").status_code == 403
    assert client2.put("/api/settings", json={"stt_model": "x"}).status_code == 403


# ------------------------------------------------- миграция первого юзера


def test_first_user_claims_orphan_jobs(db: Database) -> None:
    orphan = db.create_job(filename="боевая.wav", title="боевая", suffix=".wav")
    assert orphan.owner_id is None
    boss, claimed = create_user(db, "boss", "длинный-пароль-1")
    assert boss.is_admin is True  # первый — всегда admin, даже без флага
    assert claimed == 1
    claimed_job = db.get_job(orphan.id)
    assert claimed_job is not None and claimed_job.owner_id == boss.id
    second, claimed2 = create_user(db, "second", "длинный-пароль-2")
    assert second.is_admin is False and claimed2 == 0


def test_create_user_validation(db: Database) -> None:
    for bad_name in ("А", "x", "with space", "!!"):
        try:
            create_user(db, bad_name, "длинный-пароль-1")
        except ValueError:
            continue
        raise AssertionError(f"имя {bad_name!r} принято")
    # регистр нормализуется, а не отвергается: «UPPER» — это «upper»
    upper, _ = create_user(db, " UPPER ", "длинный-пароль-1")
    assert upper.username == "upper"
    try:
        create_user(db, "ok-name", "коротк")
    except ValueError as exc:
        assert "8" in str(exc)
    else:
        raise AssertionError("короткий пароль принят")


# ---------------------------------------------------------------- UI-контракт


def test_login_page_markup(client: Any) -> None:
    """Разметка логина и шапки — контракт (как остальные UI-тесты)."""
    html = client.get("/static/login.html").text
    assert 'id="login-username"' in html and 'id="login-password"' in html
    assert "/static/login.js" in html
    login_js = client.get("/static/login.js").text
    assert "/api/login" in login_js
    shared = client.get("/static/shared.js").text
    assert "X-CSRF-Token" in shared and "muninn_csrf" in shared
    assert "loadWhoami" in shared and "/api/logout" in shared
    for page in ("index.html", "job.html"):
        assert 'id="whoami"' in client.get(f"/static/{page}").text
    index_js = client.get("/static/index.js").text
    assert "чужая" in index_js and "settings-panel" in index_js


def test_login_pwd_field_shares_the_username_style(client: Any) -> None:
    """Поле пароля обязано краситься тем же правилом, что и поле имени.

    Селектор был `input[type=text]`, поэтому `type=password` оставался на стилях
    браузера: белое поле, чёрный текст, 0 скруглений на тёмной карточке (скрин
    владельца). Глазами это чинится за минуту и так же молча уезжает обратно,
    поэтому контракт держится тестом, а не скриншотом.
    """
    css = client.get("/static/style.css").text
    body = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    rules = [(s.strip(), d) for s, d in re.findall(r"([^{}]+)\{([^{}]*)\}", body)]

    # одно правило на все текстовые поля: тогда поля идентичны по построению
    fields = [
        (s, d)
        for s, d in rules
        if "[type=text]" in s and "var(--panel-2)" in d and "border-radius" in d
    ]
    assert fields, "нет общего правила для текстовых полей ввода"
    selector, decls = fields[0]
    assert "[type=password]" in selector, (
        f"поле type=password вне общего стиля полей ввода: {selector}"
    )
    for decl in ("background", "border", "color", "border-radius", "padding", "font", "width"):
        assert decl in decls, f"правилу полей ввода не хватает {decl!r}"

    # автозаполнение Chrome: author background не перебить, поэтому каноничный
    # приём — inset-тень вместо фона и цвет текста через text-fill-color
    autofill = [(s, d) for s, d in rules if ":-webkit-autofill" in s]
    assert autofill, "нет правила под залитое автозаполнением поля"
    assert any("[type=password]" in s for s, _ in autofill), (
        "правило автозаполнения не покрывает type=password"
    )
    blob = " ".join(d for _, d in autofill)
    assert "-webkit-box-shadow" in blob and "inset" in blob, (
        "автозаполнение чинится не inset-тенью — Chrome перекрасит фон"
    )
    assert "-webkit-text-fill-color" in blob, (
        "цвет текста при автозаполнении не задан — текст останется чёрным"
    )

    # кольцо фокуса и нативные части формы рисует браузер: без объявления темы
    # он берёт светлую палитру, и на тёмном поле фокус почти не виден
    assert "color-scheme: dark" in css, "тёмная тема не объявлена для браузера"

    # разметка: у поля пароля нет своих классов и inline-стилей — оно обязано
    # выглядеть как поле имени, а не как отдельный вид поля
    html = client.get("/static/login.html").text
    assert 'id="login-password" type="password"' in html
    assert "style=" not in html
