"""Real diarization backend (silero VAD + ECAPA + clustering).

Skipped unless the [diar] extra and the weights are present — in the Docker image
the weights are baked in and MUNINN_MODELS_DIR points at them.

Honest scope note, learned the hard way: silero-VAD does not treat synthesized
tones as speech at all (checked down to threshold 0.1), so VAD coverage on real
speech can only come from a real recording. What IS covered here: real ECAPA
embeddings, the real clustering chain on them, the embedding cache, and the clean
error the pipeline raises when VAD finds nothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import tone
from muninn.config import Settings
from muninn.db import Database
from muninn.errors import PipelineError
from muninn.paths import JobPaths
from muninn.pipeline import audio, cluster, diarize
from muninn.pipeline.runner import build_context

pytest.importorskip("torch")
pytest.importorskip("speechbrain")
pytest.importorskip("silero_vad")

# Синтетические голоса похожи друг на друга сильнее живых: на 0.65 ECAPA сливает их
# в один кластер, чистое разделение получается на 0.45. Это ровно тот свип порогов,
# который человек смотрит в логе воркера на живой записи.
SYNTH_THRESHOLD = 0.45


@pytest.fixture
def real_settings(tmp_path: Path) -> Settings:
    weights = Settings.from_env().models_dir / "ecapa"
    if not weights.exists():
        pytest.skip(f"speaker weights are not present in {weights}")
    return Settings(data_dir=tmp_path / "data", models_dir=weights.parent)


def two_voice_pcm(sample_rate: int, rounds: int = 4) -> np.ndarray:
    frames: list[np.ndarray] = []
    for index in range(rounds * 2):
        frames.append(tone(2.0, sample_rate, 110.0 if index % 2 == 0 else 230.0))
        frames.append(np.zeros(int(0.5 * sample_rate), dtype=np.int16))
    return np.concatenate(frames)


def boundaries_of(rounds: int) -> list[tuple[float, float]]:
    return [(index * 2.5, index * 2.5 + 2.0) for index in range(rounds * 2)]


def test_real_embeddings_separate_the_two_voices(real_settings: Settings, tmp_path: Path) -> None:
    sample_rate = real_settings.sample_rate
    wav_float = audio.pcm_to_float(two_voice_pcm(sample_rate))
    boundaries = boundaries_of(rounds=4)

    embeddings, meta = diarize.compute_embeddings(
        boundaries, wav_float, real_settings, tmp_path / "embs.npz"
    )
    matrix = np.array([item for item in embeddings if item is not None], dtype=np.float32)
    assert matrix.shape == (8, 192)
    assert [item["dur"] for item in meta] == [2.0] * 8

    linkage = cluster.build_linkage(matrix)
    labels = cluster.cut(linkage, SYNTH_THRESHOLD)
    truth = [1 if index % 2 == 0 else 2 for index in range(8)]
    assert len(set(labels.tolist())) == 2
    # каждый кластер — это ровно один из двух голосов
    assert len({(int(label), expected) for label, expected in zip(labels, truth, strict=True)}) == 2

    folded = cluster.fold_small_clusters(matrix, labels, min_size=4)
    renumbered = cluster.renumber_by_speech(folded, [2.0] * 8)
    assert sorted(set(renumbered)) == [1, 2]


def test_real_embeddings_are_normalized_and_cached(real_settings: Settings, tmp_path: Path) -> None:
    wav_float = audio.pcm_to_float(two_voice_pcm(real_settings.sample_rate, rounds=1))
    boundaries = [(0.2, 2.2), (3.0, 5.0), (3.2, 3.5)]  # последний слишком короток для эмбеддинга
    npz = tmp_path / "embs.npz"

    embeddings, meta = diarize.compute_embeddings(boundaries, wav_float, real_settings, npz)
    assert [item is not None for item in embeddings] == [True, True, False]
    assert meta[2]["dur"] == pytest.approx(0.3, abs=0.01)
    norms = [float(np.linalg.norm(item)) for item in embeddings if item is not None]
    assert all(abs(value - 1.0) < 1e-4 for value in norms)

    cached, cached_meta = diarize.compute_embeddings(boundaries, wav_float, real_settings, npz)
    assert cached_meta == meta
    assert np.allclose(
        np.array([e for e in cached if e is not None]),
        np.array([e for e in embeddings if e is not None]),
    )

    # протухший кэш (сегменты изменились) пересчитывается, а не переиспользуется
    stale, stale_meta = diarize.compute_embeddings(boundaries[:-1], wav_float, real_settings, npz)
    assert len(stale) == len(stale_meta) == len(boundaries) - 1


def test_real_vad_gives_up_on_synthetic_tones(real_settings: Settings) -> None:
    """silero не считает синтезированный тон речью — пайплайн обязан сказать это прямо."""
    db = Database(real_settings.db_path)
    job = db.create_job(filename="voices.wav", title="Синтетика", suffix=".wav")
    paths = JobPaths(real_settings.jobs_dir, job.id)
    paths.ensure()
    paths.source.write_bytes(
        audio.wav_bytes(two_voice_pcm(real_settings.sample_rate), real_settings.sample_rate)
    )
    audio.to_mono(paths.source, paths.mono, real_settings.sample_rate)

    ctx = build_context(db, real_settings, job)
    with pytest.raises(PipelineError, match=r"no speech|no segment is long enough"):
        diarize.diarize(ctx)
    assert not paths.segments.exists()
