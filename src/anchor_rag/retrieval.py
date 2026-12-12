from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

from .index import Index, searchable
from .models import Reranker
from .types import Chunk, Hit

Mode = Literal["lexical", "dense", "hybrid"]


def fuse(rankings: Sequence[Sequence[Hit]], constant: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: combines rankings without comparing their raw scores."""
    scores: dict[str, float] = defaultdict(float)
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk.id] += 1 / (constant + rank)
            chunks[hit.chunk.id] = hit.chunk
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [Hit(chunks[chunk_id], score) for chunk_id, score in ordered]


class Retriever:
    def __init__(self, index: Index, reranker: Reranker | None = None, pool: int = 50) -> None:
        self._index = index
        self._reranker = reranker
        self._pool = pool

    def search(
        self, query: str, k: int = 5, mode: Mode = "hybrid", rerank: bool = True
    ) -> list[Hit]:
        pool = max(k, self._pool)
        if mode == "lexical":
            hits = self._index.lexical(query, pool)
        elif mode == "dense":
            hits = self._index.dense(query, pool)
        else:
            hits = fuse([self._index.lexical(query, pool), self._index.dense(query, pool)])[:pool]
        if rerank and self._reranker and hits:
            scores = self._reranker.score(query, [searchable(h.chunk) for h in hits])
            rescored = [Hit(h.chunk, s) for h, s in zip(hits, scores, strict=True)]
            hits = sorted(rescored, key=lambda h: -h.score)
        return hits[:k]
