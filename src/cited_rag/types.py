from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    text: str
    title: str = ""


@dataclass(frozen=True, slots=True)
class Chunk:
    """A span of a document. ``start``/``end`` index into the original text."""

    id: str
    doc_id: str
    title: str
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Citation:
    marker: int
    chunk_id: str
    doc_id: str
    title: str
    start: int
    end: int


@dataclass(slots=True)
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    reason: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
