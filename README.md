# FastAPI Hybrid RAG & MCP Agent

[![CI](https://github.com/shadiyar7/fastapi-rag-mcp-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/shadiyar7/fastapi-rag-mcp-agent/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688)
![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector%20HNSW-336791)
![MCP 2.x](https://img.shields.io/badge/MCP-2.x%20Server-6E56CF)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A production-style **Hybrid RAG & Model Context Protocol (MCP)** service built with **Python 3.12**, **FastAPI**, **PostgreSQL 16 + `pgvector`**, **AWS S3 (LocalStack in Compose)**, and the official **MCP 2.x SDK (`MCPServer`)**.

It combines **HNSW dense vector search** with **relaxed `OR` PostgreSQL `tsvector` full-text search** via **Reciprocal Rank Fusion (RRF)**, streams grounded answers over **unbuffered SSE** through **pure ASGI middleware**, archives raw Markdown documents idempotently by **SHA-256** in S3 (with coordinated **`DELETE`** cleanup), exposes 3 read-only **MCP tools** to AI agents, and runs a **3-job GitHub Actions CI pipeline** including a real **`pgvector/pgvector:pg16` integration test job** and an automated **`Recall@5` / `MRR@5` / `NDCG@5` eval gate**.

> **Zero-key quick start:** Runs end-to-end with `docker compose up --build` using deterministic 384-dim feature-hashing embeddings, grounded citation synthesis, and **LocalStack 3.8** (no login token required). Optional OpenAI embeddings/chat activate via environment variables.

---

## Problem Statement

Most demo RAG apps suffer from four production defects:

1. **Fragile single-mode retrieval:** vector-only search misses exact identifiers/error codes, while naive PostgreSQL FTS (`websearch_to_tsquery` strict `AND` semantics) returns zero rows on paraphrased natural-language queries.
2. **Duplicate indexing, buffering & lifecycle drift:** re-ingesting unchanged documents wastes embedding tokens, Starlette `BaseHTTPMiddleware` buffers SSE token streams, and deleting documents leaves orphaned chunks or S3 objects behind.
3. **Unverifiable answers:** LLM responses lack exact chunk provenance (`document_id`, `chunk_id`, `s3_uri`, verbatim quote) or hallucinate when retrieval returns nothing.
4. **No agent integration or real DB test gate:** retrieval logic is locked inside REST routes with no MCP interface, no automated `Recall@5` / `MRR` regression checks, and no CI tests running against real `pgvector`.

---

## Architecture

```mermaid
flowchart LR
    RestClient["REST Client / Eval Runner"]
    Agent["MCP Client\n(Claude Desktop / Cursor)"]

    subgraph App["fastapi-rag-mcp-agent (Python 3.12)"]
        MW["Pure ASGI Middleware\nX-Request-Id · Optional X-Api-Key"]
        API["FastAPI :8000\n/api/v1/ingest · /documents/{id} · /search\n/query · /query/stream (SSE) · /chunks/{id}"]
        MCP["MCP 2.x Server (stdio)\nsearch_docs · get_document_chunk · ingest_status"]
        Ingest["IngestionService\nSHA-256 Dedup + Markdown Chunker + Delete"]
        RRF["Hybrid Retriever\nRelaxed OR FTS + HNSW -> RRF (k=60)"]
        LLM["Grounded Synthesizer\nCitations / Safe Refusal / SSE"]
    end

    PG[("PostgreSQL 16 + pgvector\nHNSW Cosine + GIN tsvector")]
    S3[("AWS S3 / LocalStack 3.8\ns3://rag-docs/documents/*")]

    RestClient --> MW --> API
    Agent -->|"stdio JSON-RPC"| MCP
    API --> Ingest
    API --> RRF
    API --> LLM
    MCP --> RRF
    Ingest --> S3
    Ingest -->|"tx replace / cascade delete"| PG
    RRF -->|"HNSW + to_tsquery OR"| PG
```

---

## Key Engineering Decisions

Detailed rationale, trade-offs, and measured before/after benchmarks are documented in:
- [docs/ADR-001-hybrid-rag-and-mcp.md](docs/ADR-001-hybrid-rag-and-mcp.md) — Dual-index PostgreSQL hybrid search, SHA-256 idempotency, and MCP 2.x architecture.
- [docs/ADR-002-relaxed-fts-and-pure-asgi-streaming.md](docs/ADR-002-relaxed-fts-and-pure-asgi-streaming.md) — Relaxed `OR` `tsquery` recovery (`0.2222 -> 1.0000` live BM25 Recall@5), pure ASGI SSE streaming, cascade deletion, and real `pgvector` CI tests.

Highlights:
- **Dual-Index PostgreSQL Hybrid Search:** stores both `pgvector` HNSW (`vector_cosine_ops`) and generated `tsvector` + GIN indexes inside PostgreSQL 16. Uses `build_fts_tsquery` (stopword-filtered, deduplicated, capped at 12 terms, joined with `|`) scored with `ts_rank_cd(..., 32)`, fused with cosine similarity via Reciprocal Rank Fusion (`1 / (k + rank)`, `k = 60`) and a lightweight lexical-coverage tie-break reranker.
- **Pure ASGI Middleware & Unbuffered SSE:** `CorrelationIdMiddleware` and `ApiKeyAuthMiddleware` implement raw ASGI `__call__(scope, receive, send)` instead of `BaseHTTPMiddleware`, keeping `POST /api/v1/query/stream` unbuffered (`Cache-Control: no-cache`, `X-Accel-Buffering: no`) while passing non-HTTP scopes straight through.
- **SHA-256 Idempotent Ingestion & Coordinated Delete:** archives raw Markdown in AWS S3 / LocalStack (`s3://<bucket>/documents/<source_key>`), skips redundant work when `content_sha256` is unchanged (`deduplicated: true`), atomically replaces chunks in one DB transaction on updates, and cascades DB + S3 cleanup on `DELETE /api/v1/documents/{document_id}`.
- **Official MCP 2.x Server Sharing Core Logic:** built on `mcp.server.mcpserver.MCPServer` (SDK v2.x replacement for v1 `FastMCP`), exposing `search_docs`, `get_document_chunk`, and `ingest_status` via `RagMcpToolkit`.
- **Grounded Citations & Safe Refusal:** returns verbatim chunk quotes and provenance; returns `grounded: false` with zero citations on empty or unmatched queries.
- **Operational Readiness:** `X-Request-Id` propagation, optional `X-Api-Key` / `Bearer` tenant auth (`X-Tenant-Id`), `/health/live`, and `/health/ready` verifying both PostgreSQL (`SELECT 1`) and S3 reachability.

---

## Quick Start

### 1. Start Full Stack (PostgreSQL `pgvector` + LocalStack S3 + FastAPI)

```bash
docker compose up --build -d
docker compose ps
```

If default host ports are occupied, override them inline:

```bash
POSTGRES_PORT=25432 LOCALSTACK_PORT=24566 API_PORT=28000 \
docker compose up --build -d
```

Verify readiness:

```bash
curl -s http://localhost:8000/health/ready
# {"status":"ready","repositoryBackend":"pgvector","repositoryHealthy":true,"storageBackend":"s3","storageHealthy":true}
```

### 2. Ingest Corpus & Run Live `pgvector` Eval Benchmark

```bash
uv run python -m evals.eval_retrieval --mode live --base-url http://localhost:8000
```

### 3. Connect an MCP Client (Claude Desktop / Cursor)

```json
{
  "mcpServers": {
    "fastapi-rag-docs": {
      "command": "uv",
      "args": ["run", "python", "-m", "app.mcp_server.server"],
      "cwd": "/absolute/path/to/fastapi-rag-mcp-agent",
      "env": {
        "POSTGRES_HOST": "localhost",
        "POSTGRES_PORT": "5432",
        "POSTGRES_USER": "rag",
        "POSTGRES_PASSWORD": "ragpassword",
        "POSTGRES_DB": "ragdb"
      }
    }
  }
}
```

### 4. Tear Down

```bash
docker compose down -v
```

---

## API Reference & Live Examples

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/ingest` | Idempotent SHA-256 Markdown ingestion -> S3 + chunk + embed + atomic upsert |
| `GET` | `/api/v1/ingest/status` | Aggregate document/chunk counts and ingestion metadata |
| `GET` | `/api/v1/ingest/{document_id}` | Status lookup for a single document |
| `DELETE` | `/api/v1/documents/{document_id}` | Cascade-deletes DB record/chunks and removes raw S3 object (`200` / `404`) |
| `POST` | `/api/v1/search` | Hybrid RRF, `bm25`, or `vector` search returning rank provenance |
| `GET` | `/api/v1/chunks/{chunk_id}` | Full chunk content with document metadata and `s3_uri` |
| `POST` | `/api/v1/query` | Grounded RAG answer with verifiable citations or safe refusal |
| `POST` | `/api/v1/query/stream` | Unbuffered SSE stream (`event: retrieval`, `event: delta`, `event: done`) |
| `GET` | `/health/live`, `/health/ready`, `/health` | K8s probes + backend summary |

### Hybrid Search Showing Dual RRF Ranks (`POST /api/v1/search`)

Captured from live PostgreSQL 16 + `pgvector` + LocalStack 3.8 on a paraphrased query:

```json
{
  "query": "Why combine tsvector full text search with embeddings using Reciprocal Rank Fusion?",
  "mode": "hybrid",
  "latency_ms": 3.232,
  "hits": [
    {
      "chunk_id": "doc-6cfa32e80917:c1",
      "document_id": "doc-6cfa32e80917",
      "source_key": "pgvector_hnsw.md",
      "title": "PostgreSQL pgvector HNSW Indexing",
      "section_heading": "Hybrid Retrieval with tsvector",
      "chunk_index": 1,
      "score": 0.038787,
      "bm25_rank": 1,
      "vector_rank": 1,
      "rrf_score": 0.032787
    },
    {
      "chunk_id": "doc-6cfa32e80917:c0",
      "document_id": "doc-6cfa32e80917",
      "source_key": "pgvector_hnsw.md",
      "title": "PostgreSQL pgvector HNSW Indexing",
      "section_heading": "Overview",
      "chunk_index": 0,
      "score": 0.034002,
      "bm25_rank": 2,
      "vector_rank": 3,
      "rrf_score": 0.032002
    }
  ]
}
```

### Unbuffered SSE Streaming (`POST /api/v1/query/stream`)

```bash
curl -sN -X POST http://localhost:8000/api/v1/query/stream \
  -H "Content-Type: application/json" \
  -H "X-Request-Id: live-sse-42" \
  -d '{"question":"How does PostgreSQL pgvector combine HNSW and tsvector?","mode":"hybrid","top_k":2}'
```

Response headers include `cache-control: no-cache`, `x-accel-buffering: no`, `content-type: text/event-stream; charset=utf-8`, and `x-request-id: live-sse-42`, streaming:
1. `event: retrieval` — retrieved citations and `retrieval_latency_ms`
2. `event: delta` — token-by-token `{"text": "..."}` frames
3. `event: done` — `grounded`, `provider`, and latency summary

---

## Measured Retrieval Evals (Live `pgvector` vs Offline Memory)

Evaluated on **14 near-neighbor engineering Markdown docs (28 chunks)** across **24 golden queries** (`exact`, `semantic`, and `multi`-document queries) using `evals/eval_retrieval.py`:

- **Hardware & Runtime:** Apple M1 Pro, 16 GB RAM, OrbStack Docker (ARM64), PostgreSQL 16 + `pgvector` HNSW + LocalStack 3.8 S3, `EMBEDDING_PROVIDER=mock` (384-dim feature hashing).

| Environment | Mode | Recall@5 | MRR@5 | NDCG@5 | p50 ms | p95 ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Live `pgvector` + LocalStack** | `bm25` (relaxed `OR` `tsquery`) | `1.0000` | `0.9792` | `0.9872` | `3.50` | `5.77` |
| **Live `pgvector` + LocalStack** | `vector` (HNSW) | `1.0000` | `1.0000` | `0.9967` | `3.04` | `3.81` |
| **Live `pgvector` + LocalStack** | **`hybrid` (RRF)** | **`1.0000`** | **`1.0000`** | **`0.9967`** | **`5.07`** | **`10.19`** |
| **Offline CI (`memory`)** | `bm25` (BM25 OKAPI) | `1.0000` | `1.0000` | `1.0000` | `0.23` | `0.30` |
| **Offline CI (`memory`)** | `vector` (cosine) | `1.0000` | `1.0000` | `0.9967` | `1.03` | `1.20` |
| **Offline CI (`memory`)** | **`hybrid` (RRF)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.50`** | **`1.67`** |

> **Before vs After ADR-002:** Switching from strict `websearch_to_tsquery` (`AND` semantics) to `build_fts_tsquery` (`OR` semantics + `ts_rank_cd(..., 32)`) lifted live PostgreSQL `bm25` **Recall@5 from `0.2222` to `1.0000`** (see [ADR-002](docs/ADR-002-relaxed-fts-and-pure-asgi-streaming.md)). Both `bm25_rank` and `vector_rank` now contribute directly to hybrid RRF rankings on paraphrased queries.

*(Note: 14 docs / 28 chunks is a compact regression corpus designed for deterministic CI gates; expanding to multi-thousand-chunk corpora will naturally widen the gap between single-mode and hybrid RRF.)*

---

## Testing, Evals & CI

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run mypy app evals tests
uv run pytest -v --cov=app --cov-report=term-missing
uv run python -m evals.eval_retrieval --mode memory --min-recall 0.85 --min-mrr 0.70

# Real PostgreSQL + pgvector integration suite
PGVECTOR_TEST_DSN="postgresql://rag:ragpassword@127.0.0.1:5432/ragdb" \
uv run pytest -v tests/test_pgvector_integration.py
```

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs **3 jobs** on every push and PR:
1. **`lint-test-eval`:** `ruff check`, `ruff format --check`, `mypy` (28 files), `pytest --cov=app` (17 unit/API/MCP tests, **87% offline coverage** before `pgvector` integration), and the automated 24-query retrieval eval gate (`Recall@5 >= 0.85`, `MRR@5 >= 0.70`).
2. **`pgvector-integration`:** starts a real **`pgvector/pgvector:pg16`** service container and runs `tests/test_pgvector_integration.py` covering schema init, HNSW + GIN FTS queries, chunk replacement, dual `bm25_rank`/`vector_rank` RRF fusion, and `ON DELETE CASCADE`.
3. **`docker-build`:** verifies `docker compose build`.

## License

[MIT](LICENSE) © 2026 Shadiyar Alakhan
