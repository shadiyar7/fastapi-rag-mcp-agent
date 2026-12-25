"""Idempotent document ingestion pipeline: SHA-256 -> S3/MinIO -> Chunk -> Embed -> Upsert."""

from __future__ import annotations

import hashlib
import uuid

from app.config import Settings
from app.ingestion.chunker import chunk_markdown
from app.ingestion.storage import ObjectStorage
from app.providers.embeddings import EmbeddingProvider
from app.retrieval.repository import ChunkWriteRecord, RetrievalRepository
from app.schemas import DocumentStatusItem, IngestDocumentRequest, IngestDocumentResponse


def compute_content_sha256(content: str) -> str:
    """Compute normalized SHA-256 digest used for idempotent ingestion."""
    normalized = content.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class IngestionService:
    """Coordinates object storage upload, chunking, embedding, and atomic DB upsert."""

    def __init__(
        self,
        *,
        repository: RetrievalRepository,
        storage: ObjectStorage,
        embedder: EmbeddingProvider,
        settings: Settings,
    ) -> None:
        self._repo = repository
        self._storage = storage
        self._embedder = embedder
        self._settings = settings

    async def ingest(self, request: IngestDocumentRequest) -> IngestDocumentResponse:
        digest = compute_content_sha256(request.content)
        existing = await self._repo.get_document_by_source(request.source_key)
        if existing is not None and existing.content_sha256 == digest:
            return IngestDocumentResponse(
                document_id=existing.document_id,
                source_key=existing.source_key,
                title=existing.title,
                s3_uri=existing.s3_uri,
                content_sha256=digest,
                chunk_count=existing.chunk_count,
                status=existing.status,
                deduplicated=True,
            )

        object_key = f"documents/{request.source_key.lstrip('/')}"
        s3_uri = await self._storage.put_text(object_key, request.content)

        raw_chunks = chunk_markdown(
            request.content,
            chunk_size_words=self._settings.chunk_size_words,
            overlap_words=self._settings.chunk_overlap_words,
        )
        texts = [f"{request.title} {c.section_heading} {c.content}" for c in raw_chunks]
        embeddings = self._embedder.embed_batch(texts)

        doc_id = existing.document_id if existing is not None else f"doc-{uuid.uuid4().hex[:12]}"
        records = [
            ChunkWriteRecord(
                chunk_id=f"{doc_id}:c{chunk.chunk_index}",
                chunk_index=chunk.chunk_index,
                section_heading=chunk.section_heading,
                content=chunk.content,
                token_count=chunk.token_count,
                embedding=vector,
            )
            for chunk, vector in zip(raw_chunks, embeddings, strict=True)
        ]

        saved = await self._repo.upsert_document(
            document_id=doc_id,
            source_key=request.source_key,
            title=request.title,
            s3_uri=s3_uri,
            content_sha256=digest,
            tags=request.tags,
            chunks=records,
        )

        return IngestDocumentResponse(
            document_id=saved.document_id,
            source_key=saved.source_key,
            title=saved.title,
            s3_uri=saved.s3_uri,
            content_sha256=saved.content_sha256,
            chunk_count=saved.chunk_count,
            status=saved.status,
            deduplicated=False,
        )

    async def delete_document(self, document_id: str) -> DocumentStatusItem | None:
        """Delete a document and its indexed chunks, then remove its raw S3 object."""
        deleted = await self._repo.delete_document(document_id)
        if deleted is None:
            return None
        object_key = f"documents/{deleted.source_key.lstrip('/')}"
        await self._storage.delete_object(object_key)
        return deleted
