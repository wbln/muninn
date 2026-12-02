"""Синтетическая «встреча» двумя голосами — чистый stdlib, без numpy.

Нужна скриптам проверки (dev_smoke), чтобы прогнать сервис на любом хосте, где
нет ни venv, ни torch. Формат — обычный mono 16-bit PCM wav 16 кГц.
"""

from __future__ import annotations

import io
import math
import struct
import wave

SAMPLE_RATE = 16000


def tone(seconds: float, f0: float, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Гармонический сигнал с огибающей: имитация одного голоса."""
    frames = int(seconds * sample_rate)
    out = bytearray()
    for index in range(frames):
        t = index / sample_rate
        value = 0.0
        for harmonic in range(1, 10):
            value += math.sin(2 * math.pi * f0 * harmonic * t + harmonic) / (harmonic**1.6)
        value *= 0.65 + 0.35 * math.sin(2 * math.pi * 3.5 * t)
        out += struct.pack("<h", int(max(-1.0, min(1.0, value)) * 20000))
    return bytes(out)


def two_voice_wav(rounds: int = 4, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Два голоса по очереди (110 Гц и 230 Гц) с паузами — 2 реплики за раунд."""
    silence = b"\x00\x00" * int(0.5 * sample_rate)
    body = bytearray()
    for _ in range(rounds):
        body += tone(2.0, 110.0, sample_rate) + silence
        body += tone(2.0, 230.0, sample_rate) + silence
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(body))
    return buffer.getvalue()


def main() -> int:
    """`python3 scripts/synth.py встреча.wav` — положить файл для загрузки в UI."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", help="куда положить wav")
    parser.add_argument("--rounds", type=int, default=4, help="сколько раундов по два голоса")
    args = parser.parse_args()
    data = two_voice_wav(rounds=args.rounds)
    with open(args.out, "wb") as handle:
        handle.write(data)
    print(f"{args.out}: {len(data)} байт, {args.rounds * 2} реплики")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
