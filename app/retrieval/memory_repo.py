"""Pure-Python BM25 + cosine vector repository for fast unit tests and CI eval gates."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime

from app.retrieval.repository import ChunkWriteRecord
from app.retrieval.rrf import fuse_rrf, rerank_hits
from app.schemas import ChunkDetailResponse, DocumentStatusItem, SearchHit, SearchMode

_WORD_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "when",
        "what",
        "how",
        "does",
        "are",
        "is",
        "in",
        "on",
        "to",
        "of",
        "a",
        "an",
        "by",
        "or",
        "as",
        "at",
        "be",
        "it",
    }
)


def _tokenize(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True)
class _StoredChunk:
    chunk_id: str
    document_id: str
    source_key: str
    title: str
    s3_uri: str
    section_heading: str
    chunk_index: int
    content: str
    token_count: int
    embedding: list[float]
    tokens: list[str]


class InMemoryRetrievalRepository:
    """In-memory BM25 (k1=1.5, b=0.75) + cosine vector + RRF implementation."""

    backend_name = "memory"

    def __init__(self, *, rrf_k: int = 60) -> None:
        self._rrf_k = rrf_k
        self._docs_by_id: dict[str, DocumentStatusItem] = {}
        self._id_by_source: dict[str, str] = {}
        self._chunks: dict[str, _StoredChunk] = {}

    async def init_schema(self) -> None:
        return None

    async def get_document_by_source(self, source_key: str) -> DocumentStatusItem | None:
        doc_id = self._id_by_source.get(source_key)
        return self._docs_by_id.get(doc_id) if doc_id else None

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
        effective_doc_id = self._id_by_source.get(source_key, document_id)
        item = DocumentStatusItem(
            document_id=effective_doc_id,
            source_key=source_key,
            title=title,
            s3_uri=s3_uri,
            content_sha256=content_sha256,
            chunk_count=len(chunks),
            status="indexed",
            tags=list(tags),
            updated_at=datetime.now(UTC),
        )
        self._docs_by_id[effective_doc_id] = item
        self._id_by_source[source_key] = effective_doc_id

        stale_ids = [cid for cid, c in self._chunks.items() if c.document_id == effective_doc_id]
        for cid in stale_ids:
            del self._chunks[cid]

        for chunk in chunks:
            cid = f"{effective_doc_id}:c{chunk.chunk_index}"
            self._chunks[cid] = _StoredChunk(
                chunk_id=cid,
                document_id=effective_doc_id,
                source_key=source_key,
                title=title,
                s3_uri=s3_uri,
                section_heading=chunk.section_heading,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                token_count=chunk.token_count,
                embedding=list(chunk.embedding),
                tokens=_tokenize(f"{title} {chunk.section_heading} {chunk.content}"),
            )
        return item

    async def list_document_status(
        self, document_id: str | None = None
    ) -> list[DocumentStatusItem]:
        if document_id is not None:
            item = self._docs_by_id.get(document_id)
            return [item] if item else []
        return sorted(self._docs_by_id.values(), key=lambda d: d.updated_at, reverse=True)

    async def count_chunks(self) -> int:
        return len(self._chunks)

    async def get_chunk(self, chunk_id: str) -> ChunkDetailResponse | None:
        c = self._chunks.get(chunk_id)
        if c is None:
            return None
        return ChunkDetailResponse(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            source_key=c.source_key,
            title=c.title,
            s3_uri=c.s3_uri,
            section_heading=c.section_heading,
            chunk_index=c.chunk_index,
            content=c.content,
            token_count=c.token_count,
        )

    async def delete_document(self, document_id: str) -> DocumentStatusItem | None:
        removed = self._docs_by_id.pop(document_id, None)
        if removed is None:
            return None
        self._id_by_source.pop(removed.source_key, None)
        stale_ids = [cid for cid, c in self._chunks.items() if c.document_id == document_id]
        for cid in stale_ids:
            del self._chunks[cid]
        return removed

    def _search_bm25(self, query: str, limit: int) -> list[SearchHit]:
        chunks = list(self._chunks.values())
        if not chunks:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        n_docs = len(chunks)
        avg_dl = sum(len(c.tokens) for c in chunks) / n_docs
        df: dict[str, int] = {}
        for term in set(q_tokens):
            df[term] = sum(1 for c in chunks if term in c.tokens)

        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, _StoredChunk]] = []
        for chunk in chunks:
            counts = Counter(chunk.tokens)
            dl = len(chunk.tokens)
            score = 0.0
            for term in q_tokens:
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            SearchHit(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                source_key=chunk.source_key,
                title=chunk.title,
                section_heading=chunk.section_heading,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                score=round(score, 6),
                bm25_rank=idx,
            )
            for idx, (score, chunk) in enumerate(scored[:limit], start=1)
        ]

    def _search_vector(self, query_embedding: list[float], limit: int) -> list[SearchHit]:
        scored = [(_cosine(query_embedding, c.embedding), c) for c in self._chunks.values()]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            SearchHit(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                source_key=chunk.source_key,
                title=chunk.title,
                section_heading=chunk.section_heading,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                score=round(score, 6),
                vector_rank=idx,
            )
            for idx, (score, chunk) in enumerate(scored[:limit], start=1)
        ]

    async def search(
        self,
        query: str,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
    ) -> list[SearchHit]:
        candidate_k = max(top_k * 4, 20)
        if mode == "bm25":
            return self._search_bm25(query, top_k)
        if mode == "vector":
            return self._search_vector(query_embedding, top_k)

        bm25_hits = self._search_bm25(query, candidate_k)
        vector_hits = self._search_vector(query_embedding, candidate_k)
        fused = fuse_rrf(bm25_hits, vector_hits, k=self._rrf_k, top_k=candidate_k)
        return rerank_hits(query, fused)[:top_k]

    async def is_healthy(self) -> bool:
        return True

    async def close(self) -> None:
        return None
