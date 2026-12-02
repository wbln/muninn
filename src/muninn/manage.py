"""Управление пользователями: ``python -m muninn.manage create-user|list-users|passwd``.

Веб-регистрация закрыта (решение владельца): юзеров заводит только этот CLI,
внутри контейнера web:

    docker exec -it muninn-muninn-web-1 python -m muninn.manage create-user <имя> --admin

Первый созданный пользователь всегда становится админом и забирает себе все
задачи с owner_id NULL (наследие до появления авторизации). Пароль при вводе
не подсвечивается, минимум 8 символов. ``passwd`` аннулирует все сессии
пользователя — старые куки после смены пароля перестают работать.
"""

from __future__ import annotations

import argparse
import getpass
import sys

from . import auth
from .config import load_settings
from .db import Database, User


def create_user(db: Database, username: str, secret: str, admin: bool = False) -> tuple[User, int]:
    """Создаёт пользователя; возвращает (user, сколько задач он забрал из NULL).

    Первый юзер — всегда admin, даже без флага: иначе боевые задачи остаются
    бесхозными, а администраторов в системе никто не заведёт.
    """
    username = username.strip().lower()
    if not auth.USERNAME_RE.match(username):
        raise ValueError("имя должно быть 2–32 символа: строчные латинские буквы, цифры, . _ -")
    if len(secret) < auth.MIN_PASSWORD_CHARS:
        raise ValueError(f"пароль короче {auth.MIN_PASSWORD_CHARS} символов")
    first = db.user_count() == 0
    user = db.create_user(username, auth.hash_password(secret), admin or first)
    claimed = db.claim_orphan_jobs(user.id) if first else 0
    return user, claimed


def change_password(db: Database, username: str, secret: str) -> User:
    if len(secret) < auth.MIN_PASSWORD_CHARS:
        raise ValueError(f"пароль короче {auth.MIN_PASSWORD_CHARS} символов")
    user = db.get_user_by_name(username.strip().lower())
    if user is None:
        raise ValueError(f"пользователь {username!r} не найден")
    db.set_password(user.id, auth.hash_password(secret))
    return user


def _prompt_password(label: str = "Пароль") -> str:
    first = getpass.getpass(f"{label}: ")
    again = getpass.getpass("Повторите пароль: ")
    if first != again:
        raise ValueError("пароли не совпали")
    return first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m muninn.manage", description="пользователи muninn (пароль спрашивает дважды)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create-user", help="создать пользователя")
    p_create.add_argument("username", help="имя (строчные латинские буквы, цифры, . _ -)")
    p_create.add_argument("--admin", action="store_true", help="выдать права администратора")

    sub.add_parser("list-users", help="список пользователей")

    p_chpw = sub.add_parser("passwd", help="сменить пароль (аннулирует все сессии пользователя)")
    p_chpw.add_argument("username")

    args = parser.parse_args(argv)
    settings = load_settings()
    db = Database(settings.db_path)
    try:
        if args.command == "create-user":
            secret = _prompt_password()
            user, claimed = create_user(db, args.username, secret, admin=args.admin)
            note = " (администратор)" if user.is_admin else ""
            print(f"Создан пользователь {user.username}{note}.")
            if claimed:
                print(f"Перешло задач без владельца: {claimed}.")
        elif args.command == "list-users":
            users = db.list_users()
            if not users:
                print("Пользователей нет. Первый — заведи себя:")
                print("  python -m muninn.manage create-user <имя> --admin")
            for user in users:
                flag = "admin" if user.is_admin else "     "
                print(f"{user.id:>3}  {flag}  {user.username:<24} создан {user.created_at}")
        elif args.command == "passwd":
            secret = _prompt_password("Новый пароль")
            user = change_password(db, args.username, secret)
            print(f"Пароль {user.username} обновлён, все его сессии аннулированы.")
    except ValueError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
