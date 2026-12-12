# anchor-rag

[![ci](https://github.com/hruthik29/anchor-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/hruthik29/anchor-rag/actions/workflows/ci.yml)

A retrieval-augmented generation service that withholds an answer when it cannot tie every sentence to a supplied source. It runs locally, with no paid API.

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
ANCHOR_OLLAMA_MODEL=llama3.2 uv run anchor-rag serve
```

On PowerShell, set the variable first: `$env:ANCHOR_OLLAMA_MODEL = "llama3.2"`.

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
| `ANCHOR_OLLAMA_MODEL` | unset | Model for answers; without it, only search is available |
| `ANCHOR_OLLAMA_URL` | `http://localhost:11434` | Ollama address |
| `ANCHOR_DB` | `data/anchor.db` | Index location |
| `ANCHOR_API_KEY` | unset | When set, `/v1` requests need a matching `X-API-Key` header |
| `ANCHOR_OFFLINE` | unset | `1` uses a non-semantic test embedder and no reranker |

Set `ANCHOR_API_KEY` before exposing the service beyond your own machine.

## Test and evaluate

```bash
uv run pytest
uv run ruff check . && uv run mypy
uv run anchor-rag benchmark
```

`benchmark` compares BM25, dense, hybrid and reranked search on the public BEIR SciFact test set, reporting nDCG@10, recall@10, MRR@10 and latency. It is slow on a CPU. Results will be added here after a complete run; none are claimed yet.

## Known limits

- The citation check is structural. It confirms that each sentence cites a supplied source, not that the source supports the claim.
- Small models sometimes decline in their own words ("the sources do not mention this [1]") instead of using the agreed signal. Those replies are returned as answers rather than marked as withheld.
- The whole index is held in memory and rebuilt after each write. This suits small collections, not millions of chunks.
- One shared API key protects the service. There are no per-user permissions on documents.
- The Dockerfile has not yet been verified with a full image build.
