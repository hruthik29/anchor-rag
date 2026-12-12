from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from anchor_rag.api import create_app
from anchor_rag.chunking import chunk_document
from anchor_rag.evaluation import ndcg, recall, reciprocal_rank
from anchor_rag.index import Index
from anchor_rag.models import HashingEmbedder
from anchor_rag.pipeline import ABSTAIN, Pipeline, verify_citations
from anchor_rag.retrieval import Retriever, fuse
from anchor_rag.types import Chunk, Document, Hit

DOCS = [
    Document("kafka", "Kafka partitions preserve order. Consumers track offsets.", "Kafka"),
    Document("postgres", "Postgres uses MVCC. Vacuum reclaims dead tuples.", "Postgres"),
]


class FakeGenerator:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, system: str, prompt: str) -> str:
        return self.reply


class BrokenGenerator:
    def generate(self, system: str, prompt: str) -> str:
        raise httpx.ConnectError("secret-host refused")


class PreferPostgres:
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float("Postgres" in t) for t in texts]


def build(reply: str = "Vacuum reclaims dead tuples [1].") -> Pipeline:
    index = Index(HashingEmbedder())
    pipeline = Pipeline(index, Retriever(index), FakeGenerator(reply))
    pipeline.ingest(DOCS)
    return pipeline


def hit(name: str) -> Hit:
    return Hit(Chunk(name, name, name, "text", 0, 4), 1.0)


@pytest.mark.parametrize("size", [5, 20, 60, 1000])
def test_chunk_offsets_are_exact_and_cover_the_text(size: int) -> None:
    text = "First sentence. Second one!\n\nA new paragraph? " + "x" * 90 + " end"
    covered: set[int] = set()
    for c in chunk_document(Document("d", text), size):
        assert text[c.start : c.end] == c.text
        assert len(c.text) <= size
        covered.update(range(c.start, c.end))
    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())


def test_blank_document_has_no_chunks() -> None:
    assert chunk_document(Document("d", "  \n\n ")) == []


def test_fusion_rewards_agreement() -> None:
    fused = fuse([[hit("a"), hit("b")], [hit("b"), hit("c")]])
    assert fused[0].chunk.id == "b"


@pytest.mark.parametrize("mode", ["lexical", "dense", "hybrid"])
def test_search_finds_the_right_document(mode: str) -> None:
    hits = build().retriever.search("vacuum dead tuples", 1, mode)  # type: ignore[arg-type]
    assert hits[0].chunk.doc_id == "postgres"


def test_reranker_controls_final_order() -> None:
    hits = Retriever(build().index, PreferPostgres()).search("kafka partitions", 2)
    assert hits[0].chunk.doc_id == "postgres"


def test_reingest_replaces_and_persists(tmp_path: Path) -> None:
    path = tmp_path / "index.db"
    index = Index(HashingEmbedder(), path)
    pipeline = Pipeline(index, Retriever(index), None)
    pipeline.ingest(DOCS)
    pipeline.ingest([Document("kafka", "Replaced content.")])
    index.close()
    reopened = Index(HashingEmbedder(), path)
    assert len(reopened) == 2
    assert reopened.lexical("offsets", 5) == []
    reopened.close()
    with pytest.raises(ValueError, match="rebuild"):
        Index(HashingEmbedder(64), path)


def test_answer_returns_source_offsets() -> None:
    answer = build().answer("What does vacuum do?")
    assert not answer.abstained
    citation = answer.citations[0]
    assert citation.doc_id == "postgres"
    assert DOCS[1].text[citation.start : citation.end] == DOCS[1].text


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (ABSTAIN, "insufficient_evidence"),
        ("No citation here.", "uncited_sentence"),
        ("Supported [1]. Unsupported.", "uncited_sentence"),
        ("Invented source [9].", "unknown_source"),
        ("", "no_citations"),
    ],
)
def test_unverifiable_answers_are_withheld(reply: str, reason: str) -> None:
    answer = build(reply).answer("question about vacuum")
    assert (answer.abstained, answer.reason, answer.text) == (True, reason, "")


def test_marker_after_full_stop_is_accepted() -> None:
    citations, problem = verify_citations("One. [1] Two. [2]", [hit("a"), hit("b")])
    assert problem is None
    assert [c.marker for c in citations] == [1, 2]


def test_empty_index_abstains() -> None:
    index = Index(HashingEmbedder())
    assert Pipeline(index, Retriever(index), FakeGenerator("x")).answer("q").reason == "no_results"


def test_metrics_match_hand_calculation() -> None:
    ranked, relevant = ["x", "a", "b"], {"a": 1, "c": 1}
    assert recall(ranked, relevant) == 0.5
    assert reciprocal_rank(ranked, relevant) == 0.5
    assert ndcg(ranked, relevant) == pytest.approx(0.6309 / 1.6309, abs=1e-4)


def test_api_round_trip_and_auth() -> None:
    client = TestClient(create_app(build(), api_key="k"))
    assert client.get("/health").json()["chunks"] == 2
    assert client.post("/v1/search", json={"query": "kafka"}).status_code == 401
    client.headers["x-api-key"] = "k"
    found = client.post("/v1/search", json={"query": "kafka offsets", "k": 1}).json()
    assert found[0]["chunk"]["doc_id"] == "kafka"
    assert client.post("/v1/answer", json={"question": "vacuum?"}).json()["citations"]
    assert client.delete("/v1/documents/kafka").status_code == 204
    assert client.get("/health").json()["chunks"] == 1
    assert client.post("/v1/search", json={"query": ""}).status_code == 422


def test_api_reports_generator_problems_without_leaking() -> None:
    pipeline = build()
    pipeline.generator = BrokenGenerator()
    response = TestClient(create_app(pipeline)).post("/v1/answer", json={"question": "vacuum"})
    assert response.status_code == 502
    assert "secret-host" not in response.text
    pipeline.generator = None
    response = TestClient(create_app(pipeline)).post("/v1/answer", json={"question": "vacuum"})
    assert response.status_code == 503
