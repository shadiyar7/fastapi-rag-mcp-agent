"""Tests for Markdown heading-aware chunking and idempotent SHA-256 ingestion."""

from __future__ import annotations

import pytest

from app.ingestion.chunker import chunk_markdown
from app.main import AppContainer
from app.schemas import IngestDocumentRequest


def test_chunk_markdown_preserves_headings_and_overlap() -> None:
    md = (
        "# Alpha Section\n"
        + " ".join(f"alpha{i}" for i in range(45))
        + "\n\n## Beta Section\n"
        + " ".join(f"beta{i}" for i in range(20))
    )
    chunks = chunk_markdown(md, chunk_size_words=30, overlap_words=10)
    assert len(chunks) == 3
    assert chunks[0].section_heading == "Alpha Section"
    assert chunks[1].section_heading == "Alpha Section"
    assert "alpha20" in chunks[1].content  # overlap carried from chunk 0
    assert chunks[2].section_heading == "Beta Section"
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_chunk_markdown_validates_bounds() -> None:
    with pytest.raises(ValueError):
        chunk_markdown("hello", chunk_size_words=0)
    with pytest.raises(ValueError):
        chunk_markdown("hello", chunk_size_words=10, overlap_words=10)


async def test_ingestion_deduplicates_identical_sha256_and_replaces_on_update(
    app_container: AppContainer,
) -> None:
    req = IngestDocumentRequest(
        source_key="guide.md",
        title="Guide",
        content="# Intro\npgvector HNSW uses graph navigation for fast cosine lookup.",
        tags=["db"],
    )
    first = await app_container.ingestion.ingest(req)
    assert first.deduplicated is False
    assert first.s3_uri == "s3://test-bucket/documents/guide.md"
    assert first.chunk_count == 1

    stored = await app_container.storage.get_text("documents/guide.md")
    assert stored == req.content

    second = await app_container.ingestion.ingest(req)
    assert second.deduplicated is True
    assert second.document_id == first.document_id

    updated = await app_container.ingestion.ingest(
        IngestDocumentRequest(
            source_key="guide.md",
            title="Guide v2",
            content="# Intro\nUpdated document mentioning Transactional Outbox.\n\n## Kafka\nDLQ.",
        )
    )
    assert updated.deduplicated is False
    assert updated.document_id == first.document_id
    assert updated.chunk_count == 2
