"""Summary stage: transcript -> structured meeting minutes through the chat model."""

from __future__ import annotations

import json
from typing import Any

from ..errors import PipelineError
from . import render
from .context import JobContext
from .gateway import GatewayClient

SYSTEM_PROMPT = """Ты — секретарь ежедневной встречи лидов разработки.
Тебе дают транскрипт встречи с метками спикеров и таймстампами.
Пиши по-русски, только по тексту транскрипта, без выдуманных фактов.

Формат ответа — markdown со следующими секциями:

## Новости
Коротко: что произошло с задачами и людьми.

## Эскалации и блокеры
Нумерованный список: суть, почему это блокер, какое решение прозвучало.

## Задачи
Таблица: | Кто | Что | Срок |. Сроки переводи из разговорных («сегодня», «на этой неделе»)\
в конкретные формулировки из контекста. Если владелец не назван — пиши «не назначен».

## Зафиксировано по процессу
Договорённости без конкретного владельца: процессы, зоны ответственности.

---
В конце одной строкой предупреди: номера задач и цифры продиктованы голосом и распознаны на слух — \
сверить в трекере перед рассылкой.

Имена собственные в транскрипте распознаются криво — оставляй написание как в тексте, не исправляй.
"""


def transcript_block(turns: list[dict[str, Any]], max_chars: int) -> tuple[str, bool]:
    """Plain-text transcript for the prompt; returns (text, truncated)."""
    lines = [f"[{turn['ts']}] {turn['label']}: {turn['text']}" for turn in turns]
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text, False
    head = text[: max_chars // 2]
    tail = text[-max_chars // 2 :]
    return f"{head}\n\n[... середина транскрипта пропущена ...]\n\n{tail}", True


def build_messages(
    title: str, turns: list[dict[str, Any]], max_chars: int, description: str | None = None
) -> list[dict[str, str]]:
    body, truncated = transcript_block(turns, max_chars)
    note = " (транскрипт длинный — середина пропущена)" if truncated else ""
    user = f"Встреча: {title}{note}"
    if description:
        user += (
            f"\n\nКонтекст встречи от пользователя: {description}\n"
            "Составь саммари с учётом этого контекста."
        )
    user += f"\n\nТранскрипт:\n{body}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def summarize(ctx: JobContext, client: GatewayClient | None = None) -> str:
    """summarize stage: transcript.json + speaker names -> summary.md."""
    if not ctx.paths.transcript_json.exists():
        raise PipelineError("transcript.json is missing — run the transcribe stage first")
    chunks = json.loads(ctx.paths.transcript_json.read_text(encoding="utf-8"))["chunks"]
    turns = render.decorate(render.merge_turns(chunks), ctx.db.names_by_number(ctx.job.id))
    if not turns:
        raise PipelineError("transcript is empty — nothing to summarize")
    ctx.report(0.1, force=True)
    client = client or GatewayClient(ctx.settings)
    messages = build_messages(
        ctx.job.title, turns, ctx.settings.summary_max_chars, ctx.job.description
    )
    text = client.chat(messages, max_tokens=ctx.settings.summary_max_tokens)
    ctx.paths.summary_md.write_text(text.rstrip() + "\n", encoding="utf-8")
    ctx.report(1.0, force=True)
    return text
