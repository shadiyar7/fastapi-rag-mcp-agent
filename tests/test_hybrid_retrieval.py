"""Tests for RRF fusion math, reranking, hybrid retrieval, and eval runner."""

from __future__ import annotations

from app.main import AppContainer
from app.retrieval.rrf import fuse_rrf, rerank_hits
from app.schemas import IngestDocumentRequest, SearchHit
from evals.eval_retrieval import run_memory_eval


def _hit(chunk_id: str, content: str, score: float = 1.0) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id="doc-1",
        source_key=f"{chunk_id}.md",
        title=chunk_id,
        section_heading="Overview",
        chunk_index=0,
        content=content,
        score=score,
    )


def test_fuse_rrf_boosts_documents_appearing_in_both_lists() -> None:
    bm25 = [_hit("a", "alpha"), _hit("b", "beta")]
    vector = [_hit("c", "gamma"), _hit("b", "beta")]

    fused = fuse_rrf(bm25, vector, k=60, top_k=3)
    assert fused[0].chunk_id == "b"
    assert fused[0].bm25_rank == 2
    assert fused[0].vector_rank == 2
    assert fused[0].rrf_score is not None and fused[0].rrf_score > fused[1].rrf_score  # type: ignore[operator]


def test_rerank_hits_prefers_higher_query_coverage() -> None:
    hits = [
        _hit("low", "database overview", score=0.03),
        _hit("high", "pgvector hnsw cosine index", score=0.03),
    ]
    ranked = rerank_hits("pgvector hnsw cosine", hits)
    assert ranked[0].chunk_id == "high"
    assert ranked[0].score > ranked[1].score


async def test_hybrid_search_returns_both_rank_fields(app_container: AppContainer) -> None:
    await app_container.ingestion.ingest(
        IngestDocumentRequest(
            source_key="outbox.md",
            title="Transactional Outbox",
            content="# Outbox\nFOR UPDATE SKIP LOCKED publishes Kafka events atomically.",
        )
    )
    await app_container.ingestion.ingest(
        IngestDocumentRequest(
            source_key="probes.md",
            title="K8s Probes",
            content="# Probes\nLiveness and readiness probes isolate transient outages.",
        )
    )
    q = "FOR UPDATE SKIP LOCKED Kafka"
    hits = await app_container.repository.search(
        q,
        app_container.embedder.embed(q),
        top_k=2,
        mode="hybrid",
    )
    assert hits[0].source_key == "outbox.md"
    assert hits[0].bm25_rank == 1
    assert hits[0].vector_rank == 1
    assert hits[0].rrf_score is not None


async def test_eval_harness_passes_thresholds() -> None:
    summary = await run_memory_eval(top_k=5)
    assert summary["hybrid"]["recall_at_k"] >= 0.85
    assert summary["hybrid"]["mrr_at_k"] >= 0.70
