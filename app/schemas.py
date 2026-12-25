"""Pydantic v2 API and retrieval domain schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

SearchMode = Literal["hybrid", "vector", "bm25"]


class IngestDocumentRequest(BaseModel):
    """Payload to ingest a Markdown or plain-text document."""

    source_key: str = Field(min_length=1, max_length=256)
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1, max_length=500_000)
    tags: list[str] = Field(default_factory=list)


class IngestDocumentResponse(BaseModel):
    """Result of an idempotent document ingestion operation."""

    document_id: str
    source_key: str
    title: str
    s3_uri: str
    content_sha256: str
    chunk_count: int
    status: str
    deduplicated: bool


class DocumentStatusItem(BaseModel):
    """Ingestion metadata for a single indexed document."""

    document_id: str
    source_key: str
    title: str
    s3_uri: str
    content_sha256: str
    chunk_count: int
    status: str
    tags: list[str] = Field(default_factory=list)
    updated_at: datetime


class IngestStatusResponse(BaseModel):
    """Summary of ingested documents."""

    total_documents: int
    total_chunks: int
    documents: list[DocumentStatusItem]


class SearchRequest(BaseModel):
    """Retrieval query supporting hybrid RRF, dense vector, or BM25/FTS modes."""

    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: SearchMode = "hybrid"


class SearchHit(BaseModel):
    """Single ranked document chunk returned from retrieval."""

    chunk_id: str
    document_id: str
    source_key: str
    title: str
    section_heading: str
    chunk_index: int
    content: str
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rrf_score: float | None = None


class SearchResponse(BaseModel):
    """Ranked retrieval response with latency metadata."""

    query: str
    mode: SearchMode
    latency_ms: float
    hits: list[SearchHit]


class ChunkDetailResponse(BaseModel):
    """Full chunk record returned by chunk lookup endpoint or MCP tool."""

    chunk_id: str
    document_id: str
    source_key: str
    title: str
    s3_uri: str
    section_heading: str
    chunk_index: int
    content: str
    token_count: int


class RagQueryRequest(BaseModel):
    """End-to-end grounded RAG question-answering request."""

    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    mode: SearchMode = "hybrid"


class Citation(BaseModel):
    """Verifiable citation pointing to an exact indexed chunk."""

    document_id: str
    chunk_id: str
    source_key: str
    title: str
    section_heading: str
    chunk_index: int
    quote: str


class RagQueryResponse(BaseModel):
    """Grounded RAG answer with citations and retrieval metadata."""

    question: str
    answer: str
    grounded: bool
    provider: str
    mode: SearchMode
    citations: list[Citation]
    retrieval_latency_ms: float
    generation_latency_ms: float
