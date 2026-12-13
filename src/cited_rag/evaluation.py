from __future__ import annotations

import json
import math
import time
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx
import numpy as np

from .index import Index
from .models import FastEmbedEmbedder, FastEmbedReranker
from .retrieval import Mode, Retriever
from .types import Chunk

SCIFACT = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
Qrels = dict[str, dict[str, int]]


def ndcg(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    gain = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    best = sorted(relevant.values(), reverse=True)[:k]
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(best))
    return gain / ideal if ideal else 0.0


def recall(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    positive = {d for d, g in relevant.items() if g > 0}
    return len(positive & set(ranked[:k])) / len(positive) if positive else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    return next((1 / i for i, d in enumerate(ranked[:k], 1) if relevant.get(d, 0) > 0), 0.0)


def load_scifact(cache: Path) -> tuple[list[Chunk], dict[str, str], Qrels]:
    root = cache / "scifact"
    if not (root / "qrels" / "test.tsv").exists():
        cache.mkdir(parents=True, exist_ok=True)
        archive = cache / "scifact.zip"
        with httpx.stream("GET", SCIFACT, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with archive.open("wb") as out:
                for block in response.iter_bytes():
                    out.write(block)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(cache)

    def rows(name: str) -> list[dict[str, str]]:
        with (root / name).open(encoding="utf-8") as lines:
            return [json.loads(line) for line in lines]

    # One chunk per abstract keeps results comparable with published document-level scores.
    chunks = [
        Chunk(r["_id"], r["_id"], r["title"], r["text"], 0, len(r["text"]))
        for r in rows("corpus.jsonl")
    ]
    qrels: Qrels = {}
    for line in (root / "qrels" / "test.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        query_id, doc_id, grade = line.split("\t")
        qrels.setdefault(query_id, {})[doc_id] = int(grade)
    queries = {r["_id"]: r["text"] for r in rows("queries.jsonl") if r["_id"] in qrels}
    return chunks, queries, qrels


def benchmark(cache: Path) -> list[dict[str, float | str]]:
    chunks, queries, qrels = load_scifact(cache)
    index = Index(FastEmbedEmbedder(), cache / "scifact.db")
    if len(index) != len(chunks):
        index.replace([c.doc_id for c in chunks], chunks)
    retriever = Retriever(index, FastEmbedReranker())
    configs: list[tuple[str, Mode, bool]] = [
        ("BM25", "lexical", False),
        ("Dense", "dense", False),
        ("Hybrid (RRF)", "hybrid", False),
        ("Hybrid + rerank", "hybrid", True),
    ]
    results: list[dict[str, float | str]] = []
    for name, mode, rerank in configs:
        retriever.search("warm up", 10, mode, rerank)
        scores, latencies = [], []
        for query_id, text in queries.items():
            began = time.perf_counter()
            hits = retriever.search(text, 10, mode, rerank)
            latencies.append((time.perf_counter() - began) * 1000)
            ranked, rel = [h.chunk.doc_id for h in hits], qrels[query_id]
            scores.append((ndcg(ranked, rel), recall(ranked, rel), reciprocal_rank(ranked, rel)))
        mean = np.mean(scores, axis=0)
        results.append(
            {
                "config": name,
                "ndcg@10": round(float(mean[0]), 4),
                "recall@10": round(float(mean[1]), 4),
                "mrr@10": round(float(mean[2]), 4),
                "p50_ms": round(float(np.percentile(latencies, 50)), 1),
                "p95_ms": round(float(np.percentile(latencies, 95)), 1),
            }
        )
    index.close()
    return results
