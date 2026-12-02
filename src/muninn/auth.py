"""Auth: пароли, токены сессий, rate-limit логина, текущий пользователь запроса.

Пароли: argon2id (argon2-cffi). Если библиотеки в образе нет — hashlib.scrypt
с n=2**15. Схема записана внутри хеша (`$argon2id$...` / `$scrypt$...`), поэтому
проверка работает на любом из двух форматов, независимо от того, чем хешировали.

Токен сессии: 32 случайных байта (hex); в БД хранится только sha256(токена),
так что дамп таблицы sessions не выдаёт живые сессии. Срок — 14 дней, скользящий
по last_seen (продлевается не чаще раза в минуту, см. Database.touch_session).

Rate-limit логина — IN-MEMORY в процессе web'а: 5 неудач с пары (IP, username)
→ лок на 15 минут. Он сбрасывается при рестарте контейнера и не синхронизируется
между процессами — это первый эшелон против брутфорса, а не его замена; боевой
вход наружу всё равно должен идти через TLS-край с HTTPS.

X-Forwarded-For / X-Forwarded-Proto верим только сокет-пэру из MUNINN_TRUSTED_PROXIES
(см. client_ip / peer_is_trusted): иначе атакующий сам выбирает ключ своего
rate-limit'а и может залочить любой чужой IP.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import secrets
import time
from collections.abc import Iterable
from contextvars import ContextVar
from typing import Any

Network = ipaddress.IPv4Network | ipaddress.IPv6Network

# --- пароли -------------------------------------------------------------------

SCRYPT_N = 2**15
SCRYPT_R = 8
SCRYPT_P = 1
MIN_PASSWORD_CHARS = 8
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,31}$")

try:  # argon2-cffi ставится из pyproject; fallback переживает её отсутствие
    from argon2 import PasswordHasher
    from argon2.exceptions import Argon2Error, VerifyMismatchError
except ImportError:  # pragma: no cover - зависит от образа
    PasswordHasher = None  # type: ignore[assignment,misc]

    class Argon2Error(Exception):
        """Заглушка, когда argon2-cffi в образе нет."""

    VerifyMismatchError = Argon2Error

_argon2 = PasswordHasher() if PasswordHasher is not None else None


def hash_password(password: str) -> str:
    if _argon2 is not None:
        return _argon2.hash(password)
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32
    )
    return f"$scrypt$n={SCRYPT_N},r={SCRYPT_R},p={SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    if not stored:
        return False
    if stored.startswith("$argon2"):
        if _argon2 is None:
            return False
        try:
            return _argon2.verify(stored, password)
        except (VerifyMismatchError, Argon2Error):
            return False
    try:
        _, scheme, salt_hex, digest_hex = stored.split("$")  # leading $ -> empty first
        if scheme != f"n={SCRYPT_N},r={SCRYPT_R},p={SCRYPT_P}":
            return False
        digest = hashlib.scrypt(
            password.encode(),
            salt=bytes.fromhex(salt_hex),
            n=SCRYPT_N,
            r=SCRYPT_R,
            p=SCRYPT_P,
            dklen=len(bytes.fromhex(digest_hex)),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest.hex(), digest_hex)


# --- токены сессий -------------------------------------------------------------

SESSION_TTL_DAYS = 14


def new_session_token() -> str:
    return secrets.token_bytes(32).hex()


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_csrf_token() -> str:
    return secrets.token_urlsafe(32)


def csrf_matches(cookie_value: str, header_value: str) -> bool:
    return (
        bool(cookie_value)
        and bool(header_value)
        and hmac.compare_digest(cookie_value, header_value)
    )


# --- rate-limit логина ---------------------------------------------------------


class LoginLimiter:
    """5 неудач с пары (IP, username) → лок на 15 минут. Состояние in-memory."""

    def __init__(self, max_failures: int = 5, lockout_s: float = 900.0) -> None:
        self.max_failures = max_failures
        self.lockout_s = lockout_s
        self._failures: dict[tuple[str, str], list[float]] = {}

    def locked_for(self, ip: str, username: str) -> float:
        """Секунд осталось под локом; 0 — не залокан."""
        key = (ip, username)
        attempts = self._failures.get(key)
        if not attempts:
            return 0.0
        now = time.monotonic()
        attempts[:] = [t for t in attempts if now - t < self.lockout_s]
        if not attempts:
            self._failures.pop(key, None)
            return 0.0
        if len(attempts) < self.max_failures:
            return 0.0
        return max(0.0, max(attempts) + self.lockout_s - now)

    def failure(self, ip: str, username: str) -> None:
        self._failures.setdefault((ip, username), []).append(time.monotonic())

    def reset(self, ip: str, username: str) -> None:
        self._failures.pop((ip, username), None)


def parse_trusted_proxies(raw: str | Iterable[Any] | None) -> tuple[Network, ...]:
    """IP/CIDR через запятую (или список) → кортеж сетей для MUNINN_TRUSTED_PROXIES.

    Мусор — ValueError, а не молчаливый пропуск: опечатка в конфиге не должна
    тихо превращаться в «доверенных прокси нет» (тогда за прокси все логин
    ключуются по IP прокси) или наоборот.
    """
    if raw is None or raw == "":
        return ()
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    nets: list[Network] = []
    for item in items:
        if isinstance(item, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
            nets.append(item)
            continue
        text = str(item).strip()
        if not text:
            continue
        try:
            nets.append(ipaddress.ip_network(text, strict=False))
        except ValueError as exc:
            raise ValueError(f"MUNINN_TRUSTED_PROXIES: не IP и не CIDR: {text!r}") from exc
    return tuple(nets)


def peer_is_trusted(request: Any, trusted: Any = ()) -> bool:
    """Сокет-пэр запроса — из доверенного списка? Только ему верим заголовкам XFF/XFP."""
    client = getattr(request, "client", None)
    host = client.host if client and client.host else ""
    if not host:
        return False
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False  # например «testclient» — не IP
    return any(addr in net for net in parse_trusted_proxies(trusted))


def client_ip(request: Any, trusted: Any = ()) -> str:
    """Реальный IP клиента.

    X-Forwarded-For принимаем только от сокета из trusted: тогда берём ПОСЛЕДНИЙ
    hop — его дописал наш край (nginx ставит реальный адрес в конец списка),
    а всё левее — подача атакующего. Иначе (прямой LAN-доступ, trusted пуст) —
    сокет-адрес: первый hop из непроверенного запроса атакующий подбирает сам,
    чем обходит rate-limit и залочивает чужие IP.
    """
    client = getattr(request, "client", None)
    peer = (client.host if client and client.host else "") or "unknown"
    if peer != "unknown" and peer_is_trusted(request, trusted):
        hops = [h.strip() for h in (request.headers.get("x-forwarded-for") or "").split(",")]
        hops = [h for h in hops if h]
        if hops:
            return hops[-1]
    return peer


# --- текущий пользователь запроса ----------------------------------------------

_current_user: ContextVar[Any] = ContextVar("muninn_current_user", default=None)


def set_current_user(user: Any) -> Any:
    return _current_user.set(user)


def reset_current_user(token: Any) -> None:
    _current_user.reset(token)


def current_user() -> Any:
    return _current_user.get()
