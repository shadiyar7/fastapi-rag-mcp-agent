# FastAPI Hybrid RAG & MCP Agent

[![CI](https://github.com/shadiyar7/fastapi-rag-mcp-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/shadiyar7/fastapi-rag-mcp-agent/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688)
![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector%20HNSW-336791)
![MCP 2.x](https://img.shields.io/badge/MCP-2.x%20Server-6E56CF)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A production-style **Hybrid RAG & Model Context Protocol (MCP)** service built with **Python 3.12**, **FastAPI**, **PostgreSQL 16 + `pgvector`**, **AWS S3 (LocalStack in Compose)**, and the official **MCP 2.x SDK (`MCPServer`)**.

It combines **HNSW dense vector search** with **PostgreSQL `tsvector` full-text search** via **Reciprocal Rank Fusion (RRF)**, archives raw uploaded Markdown documents idempotently by **SHA-256** in S3, exposes 3 read-only **MCP tools** to AI agents, and runs an automated **`Recall@5` / `MRR@5` / `NDCG@5` retrieval eval gate** in CI.

> **Zero-key quick start:** Runs end-to-end with `docker compose up --build` using deterministic 384-dim feature-hashing embeddings, grounded citation synthesis, and **LocalStack 3.8** (no login token required). Optional OpenAI embeddings/chat activate via environment variables.

---

## Problem Statement

Most demo RAG apps suffer from four production defects:

1. **Fragile single-mode retrieval:** vector-only search misses exact identifiers/error codes, while strict PostgreSQL FTS (`websearch_to_tsquery` AND semantics) returns zero rows on paraphrased natural-language queries.
2. **Duplicate indexing & drift:** re-ingesting unchanged documents wastes embedding tokens, and partial updates leave stale chunks behind.
3. **Unverifiable answers:** LLM responses lack exact chunk provenance (`document_id`, `chunk_id`, `s3_uri`, verbatim quote) or hallucinate when retrieval returns nothing.
4. **No agent integration or eval gate:** retrieval logic is locked inside REST routes with no MCP interface and no automated `Recall@5` / `MRR` regression checks.

---

## Architecture

```mermaid
flowchart LR
    RestClient["REST Client / Eval Runner"]
    Agent["MCP Client\n(Claude Desktop / Cursor)"]

    subgraph App["fastapi-rag-mcp-agent (Python 3.12)"]
        MW["Middleware\nX-Request-Id · Optional X-Api-Key"]
        API["FastAPI :8000\n/api/v1/ingest · /search · /query\n/chunks/{id} · /health/live · /health/ready"]
        MCP["MCP 2.x Server (stdio)\nsearch_docs · get_document_chunk · ingest_status"]
        Ingest["IngestionService\nSHA-256 Dedup + Markdown Chunker"]
        RRF["Hybrid Retriever\nRRF (k=60) + Lexical Reranker"]
        LLM["Grounded Synthesizer\nCitations / Safe Refusal"]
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
    Ingest -->|"tx replace chunks"| PG
    RRF -->|"HNSW + tsvector"| PG
```

---

## Key Engineering Decisions

Detailed rationale, trade-offs, and alternatives are documented in [docs/ADR-001-hybrid-rag-and-mcp.md](docs/ADR-001-hybrid-rag-and-mcp.md).

- **Dual-Index PostgreSQL Hybrid Search:** stores both `pgvector` HNSW (`vector_cosine_ops`) and generated `tsvector` + GIN indexes inside PostgreSQL 16, fused via Reciprocal Rank Fusion (`1 / (k + rank)`, `k = 60`) plus a lightweight lexical-coverage tie-break reranker.
- **SHA-256 Idempotent Ingestion & Immutable S3 Archive:** stores raw Markdown in AWS S3 / LocalStack (`s3://<bucket>/documents/<source_key>`), skips redundant work when `content_sha256` is unchanged (`deduplicated: true`), and replaces document + chunks inside one atomic DB transaction on updates.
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

## API Examples

### Grounded RAG Query (`POST /api/v1/query`)

Request:

```json
{
  "question": "How does PostgreSQL pgvector combine HNSW and tsvector?",
  "mode": "hybrid",
  "top_k": 3
}
```

Response (captured from live `pgvector` + LocalStack S3):

```json
{
  "question": "How does PostgreSQL pgvector combine HNSW and tsvector?",
  "answer": "Based on the retrieved documentation: [pgvector_hnsw.md#1] Dense embeddings capture semantic paraphrases, whereas PostgreSQL full-text search (`tsvector` with a GIN index and `websearch_to_tsquery`) excels at exact identifiers, SQL keywords, and error codes. [pgvector_hnsw.md#0] PostgreSQL `pgvector` supports approximate nearest-neighbor search using Hierarchical Navigable Small World (HNSW) graphs created with `CREATE INDEX USING hnsw (embedding vector_cosine_ops)`.",
  "grounded": true,
  "provider": "mock",
  "mode": "hybrid",
  "citations": [
    {
      "document_id": "doc-50556d11e553",
      "chunk_id": "doc-50556d11e553:c1",
      "source_key": "pgvector_hnsw.md",
      "title": "PostgreSQL pgvector HNSW Indexing",
      "section_heading": "Hybrid Retrieval with tsvector",
      "chunk_index": 1,
      "quote": "Dense embeddings capture semantic paraphrases, whereas PostgreSQL full-text search (`tsvector` with a GIN index and `websearch_to_tsquery`) excels at exact identifiers, SQL keywords, and error codes."
    }
  ],
  "retrieval_latency_ms": 1.865,
  "generation_latency_ms": 0.105
}
```

---

## Measured Retrieval Evals (Live `pgvector` vs Offline Memory)

Evaluated on **8 engineering Markdown docs (16 chunks)** across **18 golden queries** (`exact`, `semantic`, and `multi`-document queries) using `evals/eval_retrieval.py`:

- **Hardware & Runtime:** Apple M1 Pro, 16 GB RAM, OrbStack Docker (ARM64), PostgreSQL 16 + `pgvector` HNSW + LocalStack 3.8 S3, `EMBEDDING_PROVIDER=mock` (384-dim feature hashing).

| Environment | Mode | Recall@5 | MRR@5 | NDCG@5 | p50 ms | p95 ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Live `pgvector` + LocalStack** | `bm25` (`tsvector`) | `0.2222` | `0.2222` | `0.2222` | `3.23` | `4.96` |
| **Live `pgvector` + LocalStack** | `vector` (HNSW) | `1.0000` | `1.0000` | `1.0000` | `3.30` | `4.89` |
| **Live `pgvector` + LocalStack** | **`hybrid` (RRF)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`3.95`** | **`6.61`** |
| **Offline CI (`memory`)** | `bm25` (BM25 OKAPI) | `1.0000` | `1.0000` | `1.0000` | `0.16` | `0.26` |
| **Offline CI (`memory`)** | `vector` (cosine) | `1.0000` | `1.0000` | `1.0000` | `0.61` | `0.73` |
| **Offline CI (`memory`)** | **`hybrid` (RRF)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.93`** | **`1.13`** |

> **Key empirical takeaway:** PostgreSQL `websearch_to_tsquery` uses strict **AND** semantics across query tokens, so pure `bm25` misses paraphrased natural-language queries (`Recall@5 = 0.2222`). Fusing with `pgvector` HNSW via RRF recovers **`Recall@5 = 1.0000` / `MRR@5 = 1.0000`** at **`p50 = 3.95 ms`** while retaining exact lexical tie-breaking.

*(Note: 8 docs / 16 chunks is a compact regression corpus designed for deterministic CI gates; expanding to larger multi-thousand-chunk corpora will naturally widen the gap between dense-only and hybrid RRF.)*

---

## Testing, Evals & CI

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run mypy app evals tests
uv run pytest -v --cov=app --cov-report=term-missing
uv run python -m evals.eval_retrieval --mode memory --min-recall 0.85 --min-mrr 0.70
```

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs `ruff`, `mypy`, `pytest` (11 tests covering Markdown heading-aware chunking, SHA-256 idempotency & chunk replacement, RRF math & reranking, all 3 MCP 2.x tools, FastAPI endpoints, grounded citations/refusal, probes, and API-key auth), the automated retrieval eval gate, and `docker compose build`.

## License

[MIT](LICENSE) © 2026 Shadiyar Alakhan
