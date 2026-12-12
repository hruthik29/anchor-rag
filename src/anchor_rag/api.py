from __future__ import annotations

import logging
import os
import secrets
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .index import Index
from .models import (
    Embedder,
    FastEmbedEmbedder,
    FastEmbedReranker,
    HashingEmbedder,
    OllamaGenerator,
)
from .pipeline import Pipeline
from .retrieval import Mode, Retriever
from .types import Answer, Document, Hit

log = logging.getLogger("anchor_rag")


class DocumentIn(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=500_000)
    title: str = Field(default="", max_length=500)


class IngestIn(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=100)


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Mode = "hybrid"


class AnswerIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=10)


def create_app(pipeline: Pipeline, api_key: str | None = None) -> FastAPI:
    app = FastAPI(title="anchor-rag", version="0.1.0")

    def authorize(x_api_key: Annotated[str, Header()] = "") -> None:
        if api_key and not secrets.compare_digest(x_api_key.encode(), api_key.encode()):
            raise HTTPException(401, "invalid API key")

    guarded = [Depends(authorize)]

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "chunks": len(pipeline.index),
            "generator": pipeline.generator is not None,
        }

    @app.post("/v1/documents", dependencies=guarded)
    def ingest(body: IngestIn) -> dict[str, int]:
        documents = [Document(d.id, d.text, d.title) for d in body.documents]
        return {"documents": len({d.id for d in documents}), "chunks": pipeline.ingest(documents)}

    @app.delete("/v1/documents/{doc_id}", dependencies=guarded, status_code=204)
    def delete(doc_id: str) -> None:
        pipeline.index.replace([doc_id], [])

    @app.post("/v1/search", dependencies=guarded)
    def search(body: SearchIn) -> list[Hit]:
        return pipeline.retriever.search(body.query, body.k, body.mode)

    @app.post("/v1/answer", dependencies=guarded)
    def answer(body: AnswerIn) -> Answer:
        if pipeline.generator is None:
            raise HTTPException(503, "no generator configured; set ANCHOR_OLLAMA_MODEL")
        try:
            result = pipeline.answer(body.question, body.k)
        except httpx.HTTPError as error:
            log.warning("generator failed: %s", type(error).__name__)
            raise HTTPException(502, "generator unavailable") from error
        log.info("abstained=%s reason=%s t=%s", result.abstained, result.reason, result.timings_ms)
        return result

    return app


def from_env() -> FastAPI:
    offline = os.getenv("ANCHOR_OFFLINE") == "1"
    embedder: Embedder = HashingEmbedder() if offline else FastEmbedEmbedder()
    index = Index(embedder, os.getenv("ANCHOR_DB", "data/anchor.db"))
    model = os.getenv("ANCHOR_OLLAMA_MODEL")
    generator = (
        OllamaGenerator(model, os.getenv("ANCHOR_OLLAMA_URL", "http://localhost:11434"))
        if model
        else None
    )
    retriever = Retriever(index, None if offline else FastEmbedReranker())
    return create_app(Pipeline(index, retriever, generator), os.getenv("ANCHOR_API_KEY"))
