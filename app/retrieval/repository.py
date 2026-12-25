"""Async repository protocol shared by pgvector and in-memory retrieval engines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from app.schemas import ChunkDetailResponse, DocumentStatusItem, SearchHit, SearchMode


@dataclass(frozen=True)
class ChunkWriteRecord:
    """Prepared chunk record ready for atomic storage and indexing."""

    chunk_id: str
    chunk_index: int
    section_heading: str
    content: str
    token_count: int
    embedding: list[float]


class RetrievalRepository(Protocol):
    """Storage and hybrid retrieval interface."""

    backend_name: str

    async def init_schema(self) -> None:
        """Ensure required tables, extensions, and indexes exist."""
        ...

    async def get_document_by_source(self, source_key: str) -> DocumentStatusItem | None:
        """Look up existing document metadata by logical source key."""
        ...

    async def upsert_document(
        self,
        *,
        document_id: str,
        source_key: str,
        title: str,
        s3_uri: str,
        content_sha256: str,
        tags: list[str],
        chunks: list[ChunkWriteRecord],
    ) -> DocumentStatusItem:
        """Atomically persist document metadata and replace all of its indexed chunks."""
        ...

    async def list_document_status(
        self, document_id: str | None = None
    ) -> list[DocumentStatusItem]:
        """Return ingestion status for all documents or a single document_id."""
        ...

    async def count_chunks(self) -> int:
        """Return total number of indexed chunks."""
        ...

    async def get_chunk(self, chunk_id: str) -> ChunkDetailResponse | None:
        """Fetch full chunk details including document metadata and S3 URI."""
        ...

    async def delete_document(self, document_id: str) -> DocumentStatusItem | None:
        """Delete a document and all of its chunks, returning the removed metadata."""
        ...

    async def search(
        self,
        query: str,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
    ) -> list[SearchHit]:
        """Execute hybrid RRF, dense vector, or BM25/FTS retrieval."""
        ...

    async def is_healthy(self) -> bool:
        """Check backend connectivity."""
        ...

    async def close(self) -> None:
        """Release underlying connections cleanly."""
        ...
