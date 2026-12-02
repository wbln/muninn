"""Clustering and voice statistics — pure numpy/scipy, no torch, fully unit-testable.

Algorithm (same as the proven scripts in the meeting-transcription skill):
cosine distance over L2-normalized ECAPA embeddings -> average-linkage
agglomerative clustering -> cut at a distance threshold -> small clusters folded
into the nearest big centroid -> speakers renumbered by total speech.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

DEFAULT_SWEEP = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)


@dataclass(frozen=True)
class SweepRow:
    threshold: float
    n_clusters: int
    big_clusters: tuple[int, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "threshold": self.threshold,
            "n_clusters": self.n_clusters,
            "big_clusters": list(self.big_clusters),
        }


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def build_linkage(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("embeddings must be a non-empty 2D array")
    if embeddings.shape[0] == 1:
        # linkage() needs at least two observations; a single voice is one cluster.
        return np.zeros((0, 3))
    distances = pdist(unit_rows(embeddings), metric="cosine")
    return linkage(distances, method="average")


def cut(linkage_matrix: np.ndarray, threshold: float) -> np.ndarray:
    """Cluster labels (1..k) for each embedding."""
    if linkage_matrix.shape[0] == 0:
        return np.ones(1, dtype=int)
    return fcluster(linkage_matrix, t=threshold, criterion="distance")


def cut_to_n(matrix: np.ndarray, n_clusters: int, *, iterations: int = 25) -> np.ndarray:
    """Exactly ``n_clusters`` groups: spherical k-means over cosine distance.

    The automatic answer is a threshold cut of the linkage tree, but a number the
    owner types by hand must come back as exactly that many speakers.
    ``fcluster(criterion="maxclust")`` cannot promise that: it cuts the top of the
    tree, and on a real 27-minute call that peeled one-second outliers off the big
    group and answered «190 / 3 / 1 segments» instead of three people. Seeded
    k-means on the same embeddings is deterministic and keeps the groups comparable.
    """
    if n_clusters < 1:
        raise ValueError("n_clusters must be >= 1")
    total = matrix.shape[0]
    if total == 0:
        return np.ones(1, dtype=int)
    if n_clusters >= total:
        return np.arange(1, total + 1, dtype=int)

    data = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    data = data / np.where(norms > 0, norms, 1.0)

    rng = np.random.default_rng(0)  # fixed seed: the same recording, the same labels
    centroids = [data[int(rng.integers(total))]]
    while len(centroids) < n_clusters:
        nearest = np.max(data @ np.array(centroids).T, axis=1)
        scores = np.clip(1.0 - nearest, 0.0, None)
        if scores.sum() <= 0.0:
            centroids.append(data[int(rng.integers(total))])
            continue
        centroids.append(data[int(rng.choice(total, p=scores / scores.sum()))])
    centroids_array = np.array(centroids)

    labels = np.zeros(total, dtype=int)
    for _ in range(iterations):
        new_labels = np.argmax(data @ centroids_array.T, axis=1) + 1
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for number in range(1, n_clusters + 1):
            members = data[labels == number]
            if len(members) == 0:
                continue
            centroid = members.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            centroids_array[number - 1] = (
                centroid / norm if norm > 0 else centroids_array[number - 1]
            )

    _fill_empty_clusters(labels, data, n_clusters)
    return labels


def _fill_empty_clusters(labels: np.ndarray, data: np.ndarray, n_clusters: int) -> None:
    """k-means can starve a centroid; move the most distant member of the biggest group."""
    for number in range(1, n_clusters + 1):
        if (labels == number).any():
            continue
        biggest = max(
            (candidate for candidate in range(1, n_clusters + 1) if (labels == candidate).any()),
            key=lambda candidate: int((labels == candidate).sum()),
        )
        members = np.where(labels == biggest)[0]
        centroid = data[members].mean(axis=0)
        donor = members[np.argmin(data[members] @ centroid)]
        labels[donor] = number


def sweep(
    linkage_matrix: np.ndarray, thresholds: Sequence[float] = DEFAULT_SWEEP
) -> list[SweepRow]:
    """Cluster sizes per threshold — the sizes, not just the count, show the right k."""
    rows: list[SweepRow] = []
    for t in thresholds:
        labels = cut(linkage_matrix, t)
        sizes = np.bincount(labels)[1:]
        big = tuple(int(s) for s in sorted(sizes[sizes >= 5], reverse=True))
        rows.append(SweepRow(threshold=float(t), n_clusters=len(sizes), big_clusters=big))
    return rows


def fold_small_clusters(
    embeddings: np.ndarray, labels: np.ndarray, min_size: int = 4
) -> np.ndarray:
    """Reassign clusters with < min_size members to the nearest big centroid.

    Phone channels inflate cosine distances, so a handful of singletons always
    survive the cut; they are almost always fragments of an existing speaker.
    """
    labels = np.asarray(labels, dtype=int)
    if labels.size == 0:
        return labels
    counts = np.bincount(labels)
    big = [int(c) for c in range(1, labels.max() + 1) if counts[c] >= min_size]
    if not big:
        # Nothing is big enough to be an anchor (a meeting of short one-liners):
        # folding would merge everyone into one voice, so leave the partition alone.
        return labels

    unit = unit_rows(embeddings)
    centroids = {c: unit_rows(unit[labels == c].mean(axis=0, keepdims=True))[0] for c in big}
    out = labels.copy()
    big_set = set(big)
    for i, label in enumerate(labels):
        if label in big_set:
            continue
        sims = {c: float(centroids[c] @ unit[i]) for c in big}
        out[i] = max(sims, key=lambda c: sims[c])
    return out


def borrow_labels(
    boundaries: Sequence[tuple[float, float]],
    embedded_index: Sequence[int],
    labels: Sequence[int],
) -> list[int]:
    """Give segments too short for an embedding the label of the nearest voiced segment."""
    labels = list(labels)
    result = list(labels)
    embedded = list(embedded_index)
    for i, (start, _end) in enumerate(boundaries):
        if labels[i] > 0:
            continue
        best, best_dist = None, float("inf")
        for j in embedded:
            if j == i or labels[j] <= 0:
                continue
            other_start, other_end = boundaries[j]
            dist = min(abs(other_start - start), abs(other_end - start))
            if dist < best_dist:
                best, best_dist = j, dist
        result[i] = labels[best] if best is not None else 1
    return result


def renumber_by_speech(labels: Sequence[int], durations: Sequence[float]) -> list[int]:
    """Speaker 1 talks the most — stable numbering regardless of cluster ids."""
    totals: dict[int, float] = {}
    for label, duration in zip(labels, durations, strict=True):
        totals[label] = totals.get(label, 0.0) + duration
    order = sorted(totals, key=lambda c: totals[c], reverse=True)
    renumber = {label: index + 1 for index, label in enumerate(order)}
    return [renumber[label] for label in labels]


# --------------------------------------------------------------------- F0


def estimate_f0(
    frame: np.ndarray, sample_rate: int, fmin: float = 50.0, fmax: float = 400.0
) -> float:
    """Median-free pitch of one frame by autocorrelation; 0.0 when unvoiced."""
    frame = np.asarray(frame, dtype=np.float64)
    if frame.size < 64:
        return 0.0
    frame = frame - frame.mean()
    if float(np.dot(frame, frame)) <= 1e-6:
        return 0.0
    lo = max(2, int(sample_rate / fmax))
    hi = min(frame.size - 1, int(sample_rate / fmin))
    if hi <= lo:
        return 0.0
    autocorr = np.correlate(frame, frame, "full")[frame.size - 1 :][lo:hi]
    if autocorr.size == 0 or float(autocorr.max()) <= 0:
        return 0.0
    return float(sample_rate / (int(np.argmax(autocorr)) + lo))


def speaker_f0(
    audio: np.ndarray,
    sample_rate: int,
    segments: Sequence[tuple[float, float]],
    *,
    max_segments: int = 3,
    frames_per_segment: int = 6,
    min_duration: float = 1.5,
) -> float | None:
    """Median F0 over a few frames of a couple of long segments."""
    values: list[float] = []
    picked = [seg for seg in segments if seg[1] - seg[0] >= min_duration][:max_segments]
    for start, end in picked:
        a, b = int(start * sample_rate), int(end * sample_rate)
        step = sample_rate // 2
        for k in range(frames_per_segment):
            frame_start = a + k * step
            frame = audio[frame_start : frame_start + step + 400]
            if frame.size < step // 2 or a + (k + 1) * step > b:
                break
            value = estimate_f0(frame, sample_rate)
            if value > 50:
                values.append(value)
    if not values:
        return None
    return float(np.median(values))
