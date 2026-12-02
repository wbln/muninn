"""Clustering on synthetic embeddings + F0 statistics. No torch needed."""

from __future__ import annotations

import numpy as np
import pytest

from muninn.pipeline import cluster


def blob(centroid: np.ndarray, count: int, noise: float, rng: np.random.Generator) -> np.ndarray:
    points = centroid + rng.normal(0, noise, size=(count, centroid.size))
    return cluster.unit_rows(points)


@pytest.fixture
def three_voices() -> tuple[np.ndarray, list[int]]:
    """Three well separated speakers plus a couple of noisy fragments."""
    rng = np.random.default_rng(7)
    centroids = cluster.unit_rows(
        np.array(
            [
                np.concatenate([np.ones(32), np.zeros(32)]),
                np.concatenate([np.zeros(32), np.ones(16), np.zeros(16)]),
                np.concatenate([np.zeros(48), np.ones(8), np.zeros(8)]),
            ]
        )
    )
    embeddings = np.vstack(
        [
            blob(centroids[0], 20, 0.05, rng),
            blob(centroids[1], 12, 0.05, rng),
            blob(centroids[2], 8, 0.05, rng),
        ]
    )
    truth = [0] * 20 + [1] * 12 + [2] * 8
    return embeddings, truth


def test_cut_to_n_gives_exactly_n_groups() -> None:
    """Ручной N: ровно N непустых групп, детерминированно, на разделимых данных — верно."""
    rng = np.random.default_rng(7)
    centres = np.eye(8, dtype=np.float64)[:3]
    matrix = np.vstack([centre + rng.normal(0.0, 0.05, size=(6, 8)) for centre in centres])
    matrix = (matrix / np.linalg.norm(matrix, axis=1, keepdims=True)).astype(np.float32)
    truth = np.repeat([1, 2, 3], 6)

    labels = cluster.cut_to_n(matrix, 3)
    assert len(set(labels)) == 3 and len(labels) == 18
    # метки нумеруются по порядку появления, так что сверяем разбиение, а не номера
    pairs = set(zip(labels.tolist(), truth.tolist(), strict=True))
    assert len(pairs) == 3, f"смешал голоса: {sorted(pairs)}"

    assert np.array_equal(labels, cluster.cut_to_n(matrix, 3)), "не детерминированно"
    for n in (1, 2, 4):
        assert len(set(cluster.cut_to_n(matrix, n))) == n
    assert len(set(cluster.cut_to_n(matrix, 99))) == 18
    with pytest.raises(ValueError):
        cluster.cut_to_n(matrix, 0)


def test_sweep_reports_cluster_sizes(
    three_voices: tuple[np.ndarray, list[int]],
) -> None:
    embeddings, _ = three_voices
    linkage_matrix = cluster.build_linkage(embeddings)
    rows = cluster.sweep(linkage_matrix, (0.45, 0.65))
    assert [row.threshold for row in rows] == [0.45, 0.65]
    at_065 = next(row for row in rows if row.threshold == 0.65)
    assert at_065.n_clusters == 3
    assert sorted(at_065.big_clusters) == [8, 12, 20]


def test_cut_separates_the_three_voices(three_voices: tuple[np.ndarray, list[int]]) -> None:
    embeddings, truth = three_voices
    labels = cluster.cut(cluster.build_linkage(embeddings), 0.65)
    assert len(set(labels)) == 3
    # labels are 1..k and must be consistent with the ground truth partition
    mapping: dict[int, set[int]] = {}
    for label, expected in zip(labels, truth, strict=True):
        mapping.setdefault(int(label), set()).add(expected)
    assert all(len(group) == 1 for group in mapping.values())


def test_fold_small_clusters_moves_them_to_the_nearest_centroid() -> None:
    rng = np.random.default_rng(3)
    base = cluster.unit_rows(np.array([np.eye(8)[0], np.eye(8)[1]]))
    embeddings = np.vstack(
        [
            blob(base[0], 6, 0.02, rng),
            blob(base[1], 6, 0.02, rng),
            cluster.unit_rows(base[1] + rng.normal(0, 0.02, size=(1, 8))),  # one stray point
        ]
    )
    labels = np.array([1] * 6 + [2] * 6 + [3])
    folded = cluster.fold_small_clusters(embeddings, labels, min_size=4)
    assert folded.max() == 2
    assert folded[-1] == 2


def test_fold_without_a_big_cluster_keeps_everything_together() -> None:
    embeddings = cluster.unit_rows(np.eye(4))
    labels = np.array([1, 2, 3, 4])
    folded = cluster.fold_small_clusters(embeddings, labels, min_size=4)
    assert set(folded.tolist()) == {1, 2, 3, 4}


def test_borrow_labels_uses_the_temporally_nearest_segment() -> None:
    boundaries = [(0.0, 1.0), (1.2, 1.4), (5.0, 6.0)]
    labels = cluster.borrow_labels(boundaries, [0, 2], [1, 0, 2])
    assert labels == [1, 1, 2]  # the short 1.2-1.4 segment is next to segment 0


def test_renumber_by_speech_makes_the_loudest_speaker_number_one() -> None:
    labels = [5, 5, 9, 9, 9]
    durations = [1.0, 1.0, 2.0, 2.0, 2.0]
    assert cluster.renumber_by_speech(labels, durations) == [2, 2, 1, 1, 1]


@pytest.mark.parametrize("frequency", [100.0, 150.0, 220.0, 320.0])
def test_estimate_f0_recovers_a_sine(frequency: float) -> None:
    sample_rate = 16000
    t = np.arange(int(0.4 * sample_rate)) / sample_rate
    frame = np.sin(2 * np.pi * frequency * t)
    assert cluster.estimate_f0(frame, sample_rate) == pytest.approx(frequency, rel=0.03)


def test_estimate_f0_on_silence_is_zero() -> None:
    assert cluster.estimate_f0(np.zeros(16000 // 4), 16000) == 0.0


def test_speaker_f0_median_over_long_segments_only() -> None:
    sample_rate = 16000
    t = np.arange(int(6 * sample_rate)) / sample_rate
    audio = np.sin(2 * np.pi * 240 * t)
    value = cluster.speaker_f0(audio, sample_rate, [(0.0, 0.4), (1.0, 5.0)])
    assert value is not None
    assert 200 < value < 280


def test_single_embedding_does_not_break_linkage() -> None:
    embeddings = cluster.unit_rows(np.ones((1, 16)))
    assert cluster.cut(cluster.build_linkage(embeddings), 0.65).tolist() == [1]


def test_build_linkage_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        cluster.build_linkage(np.zeros((0, 8)))
