# cited-rag

[![ci](https://github.com/hruthik29/cited-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/hruthik29/cited-rag/actions/workflows/ci.yml)

A retrieval-augmented generation service that withholds an answer when it cannot tie every sentence to a supplied source. It runs locally, with no paid API.

Three replies to the same question. Only the first is returned:

<img src="docs/citations.png" width="680" alt="One answer passes; one with an uncited sentence and one with an invented source are withheld">

The check, the search and the search models are real. The three replies are written by hand, to show each outcome.

## At a glance

| | |
|---|---|
| **Problem** | A model can add a confident sentence that no source supports |
| **Approach** | Every sentence must cite a source that was actually supplied, or the whole answer is withheld |
| **Built with** | Python, FastAPI, SQLite, FastEmbed (embeddings and reranking), Ollama |
| **Checks** | Tests run without a network or any downloads |

## How it works

```mermaid
flowchart LR
    Q[Question] --> B[BM25]
    Q --> D[Dense vectors]
    B --> F[Rank fusion]
    D --> F
    F --> R[Cross-encoder rerank]
    R --> G[LLM with numbered sources]
    G --> V{Every sentence cites<br/>a supplied source?}
    V -- yes --> A[Answer + source offsets]
    V -- no --> N[Withheld, with a reason]
```

Searching two ways matters. The policy says "leave" and the question says "holiday", so keywords alone find nothing:

<img src="docs/search.png" width="680" alt="A question about holiday finds the leave policy by meaning, but not by keywords">

| Decision | Reason |
|---|---|
| BM25 and dense search together | Keywords catch exact terms; vectors catch paraphrases |
| Reciprocal rank fusion | Combines rankings without comparing incompatible raw scores |
| Exact character offsets on every chunk | A citation points to the precise span in the original document |
| SQLite as the source of truth, search in memory | One file to operate; updates replace a document atomically |
| Models behind small protocols | Tests run quickly, with no downloads or network |

## Run it

Requires [uv](https://docs.astral.sh/uv/) and, for answers, [Ollama](https://ollama.com). The embedding and reranking models download on first start.

```bash
ollama pull llama3.2
uv sync --extra models
RAG_OLLAMA_MODEL=llama3.2 uv run cited-rag serve
```

On PowerShell, set the variable first: `$env:RAG_OLLAMA_MODEL = "llama3.2"`.

```bash
curl localhost:8000/v1/documents -H 'content-type: application/json' -d '{
  "documents": [{"id": "leave", "title": "Leave policy",
    "text": "Unused leave of up to 5 days carries over to the next year."}]}'

curl localhost:8000/v1/answer -H 'content-type: application/json' \
  -d '{"question": "How many unused leave days carry over?"}'
```

Interactive API docs are at `http://localhost:8000/docs`.

| Endpoint | Purpose |
|---|---|
| `POST /v1/documents` | Add or replace documents |
| `DELETE /v1/documents/{id}` | Remove a document |
| `POST /v1/search` | Search in `lexical`, `dense` or `hybrid` mode |
| `POST /v1/answer` | Answer with citations, or withhold with a reason |
| `GET /health` | Status and index size |

| Variable | Default | Purpose |
|---|---|---|
| `RAG_OLLAMA_MODEL` | unset | Model for answers; without it, only search is available |
| `RAG_OLLAMA_URL` | `http://localhost:11434` | Ollama address |
| `RAG_DB` | `data/rag.db` | Index location |
| `RAG_API_KEY` | unset | When set, `/v1` requests need a matching `X-API-Key` header |
| `RAG_OFFLINE` | unset | `1` uses a non-semantic test embedder and no reranker |

Set `RAG_API_KEY` before exposing the service beyond your own machine.

## Where things are

| Path | What it does |
|---|---|
| [`src/cited_rag/pipeline.py`](src/cited_rag/pipeline.py) | The prompt and the citation check |
| [`src/cited_rag/retrieval.py`](src/cited_rag/retrieval.py) | Keyword and meaning search, joined and reranked |
| [`src/cited_rag/index.py`](src/cited_rag/index.py) | Storage |
| [`src/cited_rag/chunking.py`](src/cited_rag/chunking.py) | Splits documents and keeps exact positions |
| [`src/cited_rag/api.py`](src/cited_rag/api.py) | The HTTP endpoints |
| [`src/cited_rag/evaluation.py`](src/cited_rag/evaluation.py) | The SciFact benchmark |

## Test and evaluate

```bash
uv run pytest
uv run ruff check . && uv run mypy
uv run cited-rag benchmark
```

`benchmark` compares BM25, dense, hybrid and reranked search on the public BEIR SciFact test set, reporting nDCG@10, recall@10, MRR@10 and latency. It is slow on a CPU. Results will be added here after a complete run; none are claimed yet.

## Known limits

- The citation check is structural. It confirms that each sentence cites a supplied source, not that the source supports the claim.
- Small models sometimes decline in their own words ("the sources do not mention this [1]") instead of using the agreed signal. Those replies are returned as answers rather than marked as withheld.
- The whole index is held in memory and rebuilt after each write. This suits small collections, not millions of chunks.
- One shared API key protects the service. There are no per-user permissions on documents.
- The Dockerfile has not yet been verified with a full image build.
