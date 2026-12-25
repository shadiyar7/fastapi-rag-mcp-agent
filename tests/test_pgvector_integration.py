"""Real PostgreSQL + pgvector HNSW + GIN FTS integration tests.

Skipped locally when ``PGVECTOR_TEST_DSN`` is unset; always executed in CI
against a ``pgvector/pgvector:pg16`` service container and during live
Compose verification.
"""

from __future__ import annotations

import os
import uuid

import pytest

from app.providers.embeddings import HashEmbeddingProvider
from app.retrieval.pgvector_repo import PgVectorRepository
from app.retrieval.repository import ChunkWriteRecord

PGVECTOR_TEST_DSN = os.environ.get("PGVECTOR_TEST_DSN", "").strip()

pytestmark = pytest.mark.skipif(
    not PGVECTOR_TEST_DSN,
    reason="PGVECTOR_TEST_DSN is not set; skipping live pgvector integration tests.",
)


async def test_pgvector_lifecycle_hybrid_ranks_and_cascade_delete() -> None:
    embedder = HashEmbeddingProvider(dimension=384)
    repo = PgVectorRepository(PGVECTOR_TEST_DSN, embedding_dim=384, rrf_k=60)
    await repo.init_schema()

    suffix = uuid.uuid4().hex[:8]
    doc_id = f"doc-it-{suffix}"
    source_key = f"it_pgvector_{suffix}.md"
    created_doc_id: str | None = None

    try:
        assert await repo.is_healthy() is True

        v1_text = (
            "Hierarchical Navigable Small World graphs use vector_cosine_ops in pgvector "
            "to deliver low-latency approximate nearest neighbor retrieval without training."
        )
        v1_chunks = [
            ChunkWriteRecord(
                chunk_id=f"{doc_id}:c0",
                chunk_index=0,
                section_heading="HNSW Overview",
                content=v1_text,
                token_count=len(v1_text.split()),
                embedding=embedder.embed(f"pgvector HNSW {v1_text}"),
            ),
            ChunkWriteRecord(
                chunk_id=f"{doc_id}:c1",
                chunk_index=1,
                section_heading="Legacy Notes",
                content="Temporary draft paragraph slated for replacement.",
                token_count=7,
                embedding=embedder.embed("Temporary draft paragraph"),
            ),
        ]
        saved = await repo.upsert_document(
            document_id=doc_id,
            source_key=source_key,
            title="pgvector HNSW",
            s3_uri=f"s3://rag-docs/documents/{source_key}",
            content_sha256="sha-v1",
            tags=["pgvector", "integration"],
            chunks=v1_chunks,
        )
        created_doc_id = saved.document_id
        assert saved.chunk_count == 2

        # Replace chunks on re-ingest and confirm stale chunk c1 is purged.
        v2_text = (
            "Combining pgvector HNSW embeddings with PostgreSQL GIN tsvector full-text search "
            "using Reciprocal Rank Fusion avoids score calibration bugs on paraphrased queries."
        )
        v2_saved = await repo.upsert_document(
            document_id=f"doc-ignored-{suffix}",
            source_key=source_key,
            title="pgvector HNSW",
            s3_uri=f"s3://rag-docs/documents/{source_key}",
            content_sha256="sha-v2",
            tags=["pgvector"],
            chunks=[
                ChunkWriteRecord(
                    chunk_id=f"{created_doc_id}:c0",
                    chunk_index=0,
                    section_heading="Hybrid Search",
                    content=v2_text,
                    token_count=len(v2_text.split()),
                    embedding=embedder.embed(f"pgvector HNSW Hybrid Search {v2_text}"),
                )
            ],
        )
        assert v2_saved.document_id == created_doc_id
        assert v2_saved.chunk_count == 1
        assert await repo.get_chunk(f"{created_doc_id}:c1") is None

        chunk = await repo.get_chunk(f"{created_doc_id}:c0")
        assert chunk is not None
        assert chunk.source_key == source_key

        # Paraphrased natural-language query verifies relaxed OR tsquery + dual RRF ranks.
        query = "Why pair pgvector embeddings with full-text search using Reciprocal Rank Fusion?"
        q_emb = embedder.embed(query)

        bm25_hits = await repo.search(query, q_emb, top_k=5, mode="bm25")
        assert any(h.source_key == source_key for h in bm25_hits)

        vec_hits = await repo.search(query, q_emb, top_k=5, mode="vector")
        assert any(h.source_key == source_key for h in vec_hits)

        hybrid_hits = await repo.search(query, q_emb, top_k=5, mode="hybrid")
        target = next((h for h in hybrid_hits if h.source_key == source_key), None)
        assert target is not None
        assert target.bm25_rank is not None
        assert target.vector_rank is not None

        # Delete cascades to document_chunks; second delete returns None.
        deleted = await repo.delete_document(created_doc_id)
        assert deleted is not None
        assert deleted.document_id == created_doc_id
        assert await repo.get_chunk(f"{created_doc_id}:c0") is None
        assert await repo.delete_document(created_doc_id) is None
        created_doc_id = None
    finally:
        if created_doc_id is not None:
            await repo.delete_document(created_doc_id)
        await repo.close()
