from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .models import Embedder, Matrix
from .types import Chunk, Hit

_STOP = frozenset(
    re.findall(
        r"\w+",
        "a an and are as at be by for from has in is it its of on or that the to was were with",
    )
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def searchable(chunk: Chunk) -> str:
    return f"{chunk.title}\n{chunk.text}" if chunk.title else chunk.text


class BM25:
    """Okapi BM25 over an inverted index."""

    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> None:
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths: list[int] = []
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            lengths.append(len(tokens))
            for term, freq in Counter(tokens).items():
                self._postings[term].append((i, freq))
        self._n = len(lengths)
        mean = sum(lengths) / self._n if self._n else 0.0
        self._norm = [k1 * (1 - b + b * length / (mean or 1.0)) for length in lengths]
        self._k1 = k1

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (self._n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, freq in postings:
                scores[i] += idf * freq * (self._k1 + 1) / (freq + self._norm[i])
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


class _Snapshot:
    """Immutable search state, so readers never observe a half-finished update."""

    def __init__(self, chunks: list[Chunk], vectors: Matrix) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.bm25 = BM25([searchable(c) for c in chunks])


class Index:
    """SQLite is the source of truth; search runs on an in-memory snapshot."""

    def __init__(self, embedder: Embedder, path: str | Path = ":memory:") -> None:
        self._embedder = embedder
        self._write_lock = threading.Lock()
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        with self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, doc_id TEXT NOT NULL,"
                ' title TEXT NOT NULL, text TEXT NOT NULL, "start" INTEGER NOT NULL,'
                ' "end" INTEGER NOT NULL, vector BLOB NOT NULL)'
            )
            self._db.execute("CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id)")
            self._db.execute("INSERT OR IGNORE INTO meta VALUES ('embedder', ?)", (embedder.name,))
        stored = self._db.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()[0]
        if stored != embedder.name:
            self._db.close()
            raise ValueError(f"index was built with {stored!r}, not {embedder.name!r}; rebuild it")
        self._state = self._load()

    def __len__(self) -> int:
        return len(self._state.chunks)

    def close(self) -> None:
        self._db.close()

    def _load(self) -> _Snapshot:
        rows = self._db.execute(
            'SELECT id, doc_id, title, text, "start", "end", vector FROM chunks ORDER BY rowid'
        ).fetchall()
        if not rows:
            return _Snapshot([], np.zeros((0, 0), dtype=np.float32))
        vectors = np.stack([np.frombuffer(row[6], dtype=np.float32) for row in rows])
        return _Snapshot([Chunk(*row[:6]) for row in rows], vectors)

    def replace(self, doc_ids: Sequence[str], chunks: Sequence[Chunk]) -> None:
        """Atomically replace every chunk of ``doc_ids``. Re-ingesting is idempotent."""
        vectors: Matrix | list[Matrix] = (
            self._embedder.documents([searchable(c) for c in chunks]) if chunks else []
        )
        with self._write_lock:
            with self._db:
                self._db.executemany("DELETE FROM chunks WHERE doc_id = ?", [(d,) for d in doc_ids])
                self._db.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (c.id, c.doc_id, c.title, c.text, c.start, c.end, v.tobytes())
                        for c, v in zip(chunks, vectors, strict=True)
                    ],
                )
            self._state = self._load()

    def lexical(self, query: str, k: int) -> list[Hit]:
        state = self._state
        return [Hit(state.chunks[i], score) for i, score in state.bm25.search(query, k)]

    def dense(self, query: str, k: int) -> list[Hit]:
        state = self._state
        if not state.chunks:
            return []
        scores = state.vectors @ self._embedder.query(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(state.chunks[int(i)], float(scores[i])) for i in order]
