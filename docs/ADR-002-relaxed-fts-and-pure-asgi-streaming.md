# ADR-002: Relaxed OR `tsquery`, Pure ASGI Streaming, and Document Lifecycle

- **Status:** Accepted
- **Date:** 2026-12-26
- **Related:** [ADR-001](ADR-001-hybrid-rag-and-mcp.md)

## Context

Live end-to-end verification of the initial release against PostgreSQL 16 (`pgvector`) and LocalStack 3.8 uncovered two subtle production issues plus two API gaps:

1. **Strict `AND` collapse in PostgreSQL FTS:** `websearch_to_tsquery('english', $1)` requires *every* query token to appear in the matched chunk. On paraphrased natural-language questions (the 18-query baseline corpus), live `bm25` recall collapsed to **`0.2222`**, forcing `hybrid` RRF to degenerate into vector-only search on most queries (leaving `bm25_rank: null`).
2. **Response buffering in Starlette `BaseHTTPMiddleware`:** wrapping FastAPI in `BaseHTTPMiddleware` intercepts response bodies through an internal `StreamingResponse` task group, which interferes with unbuffered Server-Sent Events (SSE) flushing and adds per-request task overhead.
3. **Missing deletion lifecycle & live DB CI gate:** production knowledge bases require coordinated removal of PostgreSQL metadata, indexed chunks, and raw S3 objects (`DELETE /api/v1/documents/{document_id}`), and CI should execute real `pgvector` SQL queries rather than relying solely on an in-memory mock repository.

## Decision

1. **Relaxed `OR` `tsquery` with length-normalized `ts_rank_cd`:**
   - Added `build_fts_tsquery(query, max_terms=12)` in `app/retrieval/pgvector_repo.py` to extract lowercase `[a-z0-9_]+` tokens, drop English stopwords and single-character tokens, deduplicate in order, cap at 12 terms, and join with ` | `.
   - Switched PostgreSQL FTS scoring to `ts_rank_cd(c.search_tsv, to_tsquery('english', $1), 32)` (normalization flag `32` maps rank into `[0, 1)` via `rank / (rank + 1)`).
   - Empty sanitized queries return `[]` immediately without hitting PostgreSQL.

2. **Pure ASGI Middleware & Unbuffered SSE Streaming (`POST /api/v1/query/stream`):**
   - Replaced `BaseHTTPMiddleware` in both `CorrelationIdMiddleware` and `ApiKeyAuthMiddleware` with pure ASGI `async def __call__(self, scope, receive, send)` classes using `Headers` and `MutableHeaders`.
   - Non-HTTP scopes (lifespan, WebSockets) pass straight through untouched.
   - Added `POST /api/v1/query/stream` emitting `event: retrieval` (citations + retrieval latency), token-by-token `event: delta` frames, and `event: done` (grounding status + latencies) with `Cache-Control: no-cache` and `X-Accel-Buffering: no`.
   - For `OpenAIRAGLLMClient`, structured JSON grounding executes in a worker thread before emitting `delta`/`done` so unverified `cited_ids` are never leaked mid-stream.

3. **Coordinated Document Deletion (`DELETE /api/v1/documents/{document_id}`):**
   - `PgVectorRepository.delete_document` executes `DELETE FROM documents WHERE document_id = $1 RETURNING *`, cascading to `document_chunks` via the foreign key `ON DELETE CASCADE`.
   - `IngestionService.delete_document` removes the matching raw Markdown object from S3/LocalStack after the DB row is deleted, returning `200` with deleted metadata or `404` when absent.

4. **Expanded Near-Neighbor Eval Corpus & Real `pgvector` CI Job:**
   - Expanded the golden corpus from **8 docs / 18 queries** to **14 docs (28 chunks) / 24 queries**, adding near-neighbor engineering topics (`postgres_indexing.md`, `kafka_dlq_patterns.md`, `redis_rate_limiting.md`, `sse_vs_signalr.md`, `otel_prometheus_metrics.md`, `docker_multistage_security.md`).
   - Added `tests/test_pgvector_integration.py` (gated by `PGVECTOR_TEST_DSN`) and a dedicated `pgvector-integration` job in `.github/workflows/ci.yml` backed by a real `pgvector/pgvector:pg16` service container.

## Measured Consequences

On Apple M1 Pro (16 GB RAM, OrbStack Docker, ARM64), PostgreSQL 16 + `pgvector` + LocalStack 3.8:

| Metric | Before (`websearch_to_tsquery` AND, 18 queries) | After (relaxed `OR` `tsquery`, 24 queries) |
| :--- | :---: | :---: |
| Live `bm25` `Recall@5` | `0.2222` | **`1.0000`** |
| Live `bm25` `MRR@5` | `0.2222` | **`0.9792`** |
| Live `bm25` `NDCG@5` | `0.2222` | **`0.9872`** |
| Live `hybrid` `Recall@5` | `1.0000` | **`1.0000`** |
| Live `hybrid` `MRR@5` | `1.0000` | **`1.0000`** |
| Live `hybrid` `p50 / p95` | `3.95 ms / 6.61 ms` | `5.07 ms / 10.19 ms` |

- Both `bm25_rank` and `vector_rank` are now populated on paraphrased live hybrid hits (e.g. `bm25_rank: 1, vector_rank: 1, rrf_score: 0.032787`), turning RRF into a genuine two-signal rank fusion rather than a vector-only fallback.
- Trade-off: relaxed `OR` queries scan more GIN posting entries than strict `AND` queries, explaining the modest latency increase (`p50` `3.95 ms -> 5.07 ms`) in exchange for dramatic recall recovery (`0.2222 -> 1.0000`). Capping at 12 unique content terms bounds worst-case `tsquery` cost.
