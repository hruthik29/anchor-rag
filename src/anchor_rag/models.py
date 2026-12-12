"""Model adapters. Everything the pipeline needs is expressed as a small Protocol."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import httpx
import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float32]


class Embedder(Protocol):
    name: str

    def documents(self, texts: Sequence[str]) -> Matrix: ...
    def query(self, text: str) -> Matrix: ...


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class Generator(Protocol):
    def generate(self, system: str, prompt: str) -> str: ...


def normalize(matrix: Matrix) -> Matrix:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.asarray(matrix / np.maximum(norms, 1e-12), dtype=np.float32)


class HashingEmbedder:
    """Deterministic, download-free embedder for tests and CI. Not semantic."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def documents(self, texts: Sequence[str]) -> Matrix:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                value = int.from_bytes(digest, "big")
                out[row, value % self.dim] += 1.0 if value >> 63 else -1.0
        return normalize(out)

    def query(self, text: str) -> Matrix:
        return np.asarray(self.documents([text])[0], dtype=np.float32)


class FastEmbedEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model)

    def documents(self, texts: Sequence[str]) -> Matrix:
        vectors = list(self._model.embed(list(texts), batch_size=32))
        return normalize(np.asarray(vectors, dtype=np.float32))

    def query(self, text: str) -> Matrix:
        return normalize(np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32))


class FastEmbedReranker:
    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(texts))]


class OllamaGenerator:
    def __init__(self, model: str, base_url: str = "http://localhost:11434") -> None:
        self.model = model
        self._client = httpx.Client(base_url=base_url, timeout=120)

    def generate(self, system: str, prompt: str) -> str:
        response = self._client.post(
            "/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "options": {"temperature": 0},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        response.raise_for_status()
        return str(response.json()["message"]["content"])
