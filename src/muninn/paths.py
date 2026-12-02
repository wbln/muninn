"""Filesystem layout of a job: one directory per job, artifacts named by stage."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# Artifacts that may be downloaded through the API (whitelist, never a raw path).
ARTIFACT_NAMES = (
    "01_mono.wav",
    "segments.json",
    "transcript.json",
    "transcript.md",
    "summary.md",
)

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._\-\u0400-\u04FF ]+")


def safe_filename(name: str) -> str:
    """Keep the upload name readable but harmless (no path separators, no control chars)."""
    base = Path(name).name
    base = _SAFE_NAME.sub("_", base).strip(" .")
    return base[:180] or "upload"


@dataclass(frozen=True)
class JobPaths:
    root: Path
    job_id: str

    @property
    def dir(self) -> Path:
        return self.root / self.job_id

    @property
    def source(self) -> Path:
        """Original upload; extension depends on the container the user gave us."""
        marker = self.dir / ".source_ext"
        if marker.exists():
            return self.dir / f"source{marker.read_text(encoding='utf-8')}"
        return self.dir / "source"

    def source_for(self, suffix: str) -> Path:
        return self.dir / f"source{suffix}"

    @property
    def mono(self) -> Path:
        return self.dir / "01_mono.wav"

    @property
    def embeddings(self) -> Path:
        return self.dir / "embs.npz"

    @property
    def segments(self) -> Path:
        return self.dir / "segments.json"

    @property
    def transcript_json(self) -> Path:
        return self.dir / "transcript.json"

    @property
    def transcript_md(self) -> Path:
        return self.dir / "transcript.md"

    @property
    def summary_md(self) -> Path:
        return self.dir / "summary.md"

    @property
    def chunks_dir(self) -> Path:
        return self.dir / "chunks"

    def ensure(self) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        return self.dir

    def artifact(self, name: str) -> Path:
        if name not in ARTIFACT_NAMES:
            raise KeyError(f"unknown artifact {name!r}")
        return self.dir / name
