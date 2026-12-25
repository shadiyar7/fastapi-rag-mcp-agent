# ADR-001: Hybrid Retrieval (`pgvector` HNSW + FTS `tsvector` + RRF), Idempotent S3 Ingestion, and Shared MCP 2.x Server

- **Status:** Accepted
- **Date:** 2026-12-25
- **Context:** `fastapi-rag-mcp-agent`

## Context

Engineering documentation search combines two very different query profiles:
1. **Exact technical queries** (SQL syntax, error codes, config keys, class names such as `FOR UPDATE SKIP LOCKED`, `SET ... NX`, or `websearch_to_tsquery`).
2. **Semantic paraphrases** (natural-language questions that describe a concept without repeating exact identifiers).

Naive dense-only vector search can miss exact identifiers, while naive BM25/FTS fails when synonyms or paraphrasing break `AND` token matching. Meanwhile, re-indexing changed documents naively wastes embedding tokens and leaves stale chunks behind.

## Decisions

### 1. Dual-Index Hybrid Retrieval Fused via Reciprocal Rank Fusion (RRF)

- Every chunk in `document_chunks` is indexed twice inside PostgreSQL 16:
  - **HNSW cosine index (`pgvector`)** on `embedding vector(384)` for approximate nearest-neighbor semantic recall without training phases.
  - **Generated `tsvector` + GIN index** over `section_heading || ' ' || content` for exact lexical matching via `websearch_to_tsquery('english', $1)` and `ts_rank_cd`.
- Results from both legs (`candidate_k = max(top_k * 4, 20)`) are merged with **Reciprocal Rank Fusion** (`1 / (k + rank)`, `k = 60`), avoiding brittle score-scale calibration between cosine similarity and `ts_rank_cd`.
- A lightweight deterministic lexical-coverage tie-break reranker (`rerank_hits`) promotes chunks matching a higher fraction of query terms.

### 2. SHA-256 Idempotent Ingestion & Immutable S3 Object Storage

- Raw uploaded Markdown files are archived in S3-compatible storage (AWS S3 in production, **LocalStack** in local Docker Compose) under `s3://<bucket>/documents/<source_key>`.
- Normalized content is hashed with **SHA-256**; duplicate uploads for the same `source_key` short-circuit cleanly with `deduplicated=True` (zero redundant S3 uploads, embedding calls, or DB writes).
- Updates replace document metadata and delete/re-insert all child chunks inside a single PostgreSQL transaction so readers never see partial documents.

### 3. Official MCP 2.x Server Sharing the Core Toolkit

- `app/mcp_server/server.py` uses the official Python `mcp` 2.x SDK (`MCPServer` from `mcp.server.mcpserver`, replacing v1 `FastMCP`) and exposes 3 read-only tools: `search_docs`, `get_document_chunk`, and `ingest_status`.
- All 3 tools delegate to `RagMcpToolkit`, reusing the exact `RetrievalRepository` and `EmbeddingProvider` abstractions tested by FastAPI and CI evals.

### 4. Reproducible Offline CI Eval Gate

- `evals/eval_retrieval.py` evaluates an 8-document engineering corpus against an 18-query golden dataset (`exact`, `semantic`, and `multi` categories) across `bm25`, `vector`, and `hybrid` modes.
- CI enforces `--min-recall 0.85` and `--min-mrr 0.70` in `--mode memory`, while `--mode live` executes the exact same benchmark against live PostgreSQL `pgvector` + LocalStack S3.

## Consequences

- Running `pgvector` + FTS inside PostgreSQL avoids operating a separate vector database for small-to-medium knowledge bases while preserving transactional consistency between metadata, text, and vectors.
- Using LocalStack in Compose mirrors AWS S3 APIs (`boto3`) cleanly without requiring paid cloud credentials or unavailable registry images.
- Swapping `mock` hash embeddings for OpenAI `text-embedding-3-small` requires only setting environment variables and replaying raw documents from S3.
