"""Rendering of the transcript: structured turns for the UI and markdown for humans."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

GENDER_LABEL = {"F": "женский", "M": "мужской"}

HEADER_TAIL = (
    "",
    "> Внимательно: реплики внахлёст склеены в один блок одного спикера;",
    "> термины и имена распознаны на слух и могут быть написаны фонетически — сверяйте по смыслу.",
)


def header_notes(stt_label: str) -> tuple[str, ...]:
    return (
        f"Запись: {stt_label} (через LiteLLM) + локальная диаризация (silero-VAD + ECAPA).",
        *HEADER_TAIL,
    )


def fmt_ts(seconds: float) -> str:
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def merge_turns(chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chunks -> turns: drop silence, glue consecutive blocks of the same speaker."""
    turns: list[dict[str, Any]] = []
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        if not text:
            continue
        if turns and turns[-1]["speaker"] == chunk["speaker"]:
            turns[-1]["text"] = f"{turns[-1]['text']} {text}".strip()
            turns[-1]["end"] = chunk["end"]
        else:
            turns.append(
                {
                    "speaker": chunk["speaker"],
                    "start": chunk["start"],
                    "end": chunk["end"],
                    "text": text,
                }
            )
    return turns


def label_for(speaker: int, names: dict[int, str]) -> str:
    return names.get(speaker, f"Спикер {speaker}")


def decorate(turns: list[dict[str, Any]], names: dict[int, str]) -> list[dict[str, Any]]:
    return [
        {
            **turn,
            "label": label_for(turn["speaker"], names),
            "ts": fmt_ts(turn["start"]),
        }
        for turn in turns
    ]


def speaker_rows(speakers: Sequence[dict[str, Any]], names: dict[int, str]) -> list[dict[str, Any]]:
    rows = []
    for speaker in speakers:
        number = int(speaker["number"])
        rows.append(
            {
                "number": number,
                "label": names.get(number, f"Спикер {number}"),
                "minutes": round(float(speaker.get("minutes", 0.0)), 2),
                "segments": int(speaker.get("segments", 0)),
                "f0": speaker.get("f0"),
                "gender": speaker.get("gender"),
                "gender_label": GENDER_LABEL.get(speaker.get("gender") or "", "—"),
            }
        )
    return rows


def render_markdown(
    title: str,
    turns: list[dict[str, Any]],
    speakers: list[dict[str, Any]],
    stt_label: str = "STT",
) -> str:
    lines = [f"# Транскрипт встречи — {title}", ""]
    lines.extend(header_notes(stt_label))
    lines.append("")
    if speakers:
        lines.append("## Спикеры")
        lines.append("")
        lines.append("| Спикер | Имя | Минут речи | Реплик | Медианная F0 | Пол по F0 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for row in speakers:
            f0 = "—" if row["f0"] is None else f"{row['f0']:.0f} Гц"
            lines.append(
                f"| {row['number']} | {row['label']} | {row['minutes']:.1f} | "
                f"{row['segments']} | {f0} | {row['gender_label']} |"
            )
        lines.append("")
    lines.append("## Текст")
    lines.append("")
    for turn in turns:
        lines.append(f"**{turn['label']}** [{turn['ts']}] {turn['text']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
