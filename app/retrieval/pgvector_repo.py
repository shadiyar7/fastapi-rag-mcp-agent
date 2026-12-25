"""PostgreSQL + pgvector HNSW + FTS tsvector hybrid retrieval repository."""

from __future__ import annotations

import json
import re

import asyncpg

from app.retrieval.repository import ChunkWriteRecord
from app.retrieval.rrf import fuse_rrf, rerank_hits
from app.schemas import ChunkDetailResponse, DocumentStatusItem, SearchHit, SearchMode

_FTS_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_FTS_STOPWORDS: frozenset[str] = frozenset(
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
        "where",
        "why",
        "which",
        "who",
        "what",
        "how",
        "does",
        "did",
        "do",
        "should",
        "would",
        "could",
        "can",
        "will",
        "are",
        "is",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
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
        "it",
        "its",
        "not",
        "about",
        "between",
        "after",
        "before",
        "over",
        "under",
        "than",
        "then",
        "also",
        "more",
        "most",
        "some",
        "such",
        "our",
        "your",
        "their",
    }
)


def build_fts_tsquery(query: str, *, max_terms: int = 12) -> str:
    """Build a relaxed OR ``tsquery`` expression from free-text queries.

    PostgreSQL's ``websearch_to_tsquery`` uses strict AND semantics across all
    tokens, which crushes recall on paraphrased natural-language questions.
    Joining sanitized, deduplicated content terms with ``|`` restores recall
    while ``ts_rank_cd(..., 32)`` rewards documents matching more terms densely.
    """
    seen: set[str] = set()
    terms: list[str] = []
    for token in _FTS_TOKEN_RE.findall(query.lower()):
        if len(token) <= 1 or token in _FTS_STOPWORDS or token in seen:
            continue
        seen.add(token)
        terms.append(token)
        if len(terms) >= max_terms:
            break
    return " | ".join(terms)


def _format_vector(values: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in values) + "]"


class PgVectorRepository:
    """Production asyncpg repository combining pgvector HNSW and PostgreSQL GIN FTS."""

    backend_name = "pgvector"

    def __init__(self, dsn: str, *, embedding_dim: int = 384, rrf_k: int = 60) -> None:
        self._dsn = dsn
        self._embedding_dim = embedding_dim
        self._rrf_k = rrf_k
        self._pool: asyncpg.Pool | None = None

    async def _get_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            self._pool = await asyncpg.create_pool(self._dsn, min_size=1, max_size=10)
        return self._pool

    async def init_schema(self) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    source_key TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    s3_uri TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'indexed',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            await conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    section_heading TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    embedding vector({self._embedding_dim}) NOT NULL,
                    search_tsv tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', coalesce(section_heading, '') || ' ' || content)
                    ) STORED
                )
                """
            )
            await conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                ON document_chunks USING hnsw (embedding vector_cosine_ops)
                """
            )
            await conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv_gin
                ON document_chunks USING gin (search_tsv)
                """
            )

    @staticmethod
    def _row_to_status(row: asyncpg.Record) -> DocumentStatusItem:
        return DocumentStatusItem(
            document_id=str(row["document_id"]),
            source_key=str(row["source_key"]),
            title=str(row["title"]),
            s3_uri=str(row["s3_uri"]),
            content_sha256=str(row["content_sha256"]),
            chunk_count=int(row["chunk_count"]),
            status=str(row["status"]),
            tags=list(json.loads(str(row["tags_json"] or "[]"))),
            updated_at=row["updated_at"],
        )

    async def get_document_by_source(self, source_key: str) -> DocumentStatusItem | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM documents WHERE source_key = $1",
                source_key,
            )
        return self._row_to_status(row) if row else None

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
        pool = await self._get_pool()
        tags_json = json.dumps(tags)
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                """
                INSERT INTO documents (
                    document_id, source_key, title, s3_uri, content_sha256,
                    chunk_count, status, tags_json, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6, 'indexed', $7, NOW())
                ON CONFLICT (source_key) DO UPDATE SET
                    title = EXCLUDED.title,
                    s3_uri = EXCLUDED.s3_uri,
                    content_sha256 = EXCLUDED.content_sha256,
                    chunk_count = EXCLUDED.chunk_count,
                    status = 'indexed',
                    tags_json = EXCLUDED.tags_json,
                    updated_at = NOW()
                RETURNING *
                """,
                document_id,
                source_key,
                title,
                s3_uri,
                content_sha256,
                len(chunks),
                tags_json,
            )
            assert row is not None
            effective_doc_id = str(row["document_id"])
            await conn.execute(
                "DELETE FROM document_chunks WHERE document_id = $1",
                effective_doc_id,
            )
            if chunks:
                await conn.executemany(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, document_id, chunk_index, section_heading,
                        content, token_count, embedding
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7::vector)
                    """,
                    [
                        (
                            f"{effective_doc_id}:c{c.chunk_index}",
                            effective_doc_id,
                            c.chunk_index,
                            c.section_heading,
                            c.content,
                            c.token_count,
                            _format_vector(c.embedding),
                        )
                        for c in chunks
                    ],
                )
            return self._row_to_status(row)

    async def list_document_status(
        self, document_id: str | None = None
    ) -> list[DocumentStatusItem]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            if document_id is not None:
                rows = await conn.fetch(
                    "SELECT * FROM documents WHERE document_id = $1",
                    document_id,
                )
            else:
                rows = await conn.fetch("SELECT * FROM documents ORDER BY updated_at DESC")
        return [self._row_to_status(row) for row in rows]

    async def count_chunks(self) -> int:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            value = await conn.fetchval("SELECT COUNT(*) FROM document_chunks")
        return int(value or 0)

    async def get_chunk(self, chunk_id: str) -> ChunkDetailResponse | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT
                    c.chunk_id, c.document_id, d.source_key, d.title, d.s3_uri,
                    c.section_heading, c.chunk_index, c.content, c.token_count
                FROM document_chunks c
                JOIN documents d ON d.document_id = c.document_id
                WHERE c.chunk_id = $1
                """,
                chunk_id,
            )
        if row is None:
            return None
        return ChunkDetailResponse(
            chunk_id=str(row["chunk_id"]),
            document_id=str(row["document_id"]),
            source_key=str(row["source_key"]),
            title=str(row["title"]),
            s3_uri=str(row["s3_uri"]),
            section_heading=str(row["section_heading"]),
            chunk_index=int(row["chunk_index"]),
            content=str(row["content"]),
            token_count=int(row["token_count"]),
        )

    async def delete_document(self, document_id: str) -> DocumentStatusItem | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "DELETE FROM documents WHERE document_id = $1 RETURNING *",
                document_id,
            )
        return self._row_to_status(row) if row is not None else None

    async def _search_bm25(
        self, conn: asyncpg.Connection, query: str, limit: int
    ) -> list[SearchHit]:
        tsquery = build_fts_tsquery(query)
        if not tsquery:
            return []
        rows = await conn.fetch(
            """
            SELECT
                c.chunk_id, c.document_id, d.source_key, d.title,
                c.section_heading, c.chunk_index, c.content,
                ts_rank_cd(c.search_tsv, to_tsquery('english', $1), 32) AS rank_score
            FROM document_chunks c
            JOIN documents d ON d.document_id = c.document_id
            WHERE c.search_tsv @@ to_tsquery('english', $1)
            ORDER BY rank_score DESC
            LIMIT $2
            """,
            tsquery,
            limit,
        )
        return [
            SearchHit(
                chunk_id=str(r["chunk_id"]),
                document_id=str(r["document_id"]),
                source_key=str(r["source_key"]),
                title=str(r["title"]),
                section_heading=str(r["section_heading"]),
                chunk_index=int(r["chunk_index"]),
                content=str(r["content"]),
                score=round(float(r["rank_score"]), 6),
                bm25_rank=idx,
            )
            for idx, r in enumerate(rows, start=1)
        ]

    async def _search_vector(
        self, conn: asyncpg.Connection, query_embedding: list[float], limit: int
    ) -> list[SearchHit]:
        vec_literal = _format_vector(query_embedding)
        rows = await conn.fetch(
            """
            SELECT
                c.chunk_id, c.document_id, d.source_key, d.title,
                c.section_heading, c.chunk_index, c.content,
                1 - (c.embedding <=> $1::vector) AS cosine_sim
            FROM document_chunks c
            JOIN documents d ON d.document_id = c.document_id
            ORDER BY c.embedding <=> $1::vector
            LIMIT $2
            """,
            vec_literal,
            limit,
        )
        return [
            SearchHit(
                chunk_id=str(r["chunk_id"]),
                document_id=str(r["document_id"]),
                source_key=str(r["source_key"]),
                title=str(r["title"]),
                section_heading=str(r["section_heading"]),
                chunk_index=int(r["chunk_index"]),
                content=str(r["content"]),
                score=round(float(r["cosine_sim"]), 6),
                vector_rank=idx,
            )
            for idx, r in enumerate(rows, start=1)
        ]

    async def search(
        self,
        query: str,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
    ) -> list[SearchHit]:
        pool = await self._get_pool()
        candidate_k = max(top_k * 4, 20)
        async with pool.acquire() as conn:
            if mode == "bm25":
                return (await self._search_bm25(conn, query, top_k))[:top_k]
            if mode == "vector":
                return (await self._search_vector(conn, query_embedding, top_k))[:top_k]

            bm25_hits = await self._search_bm25(conn, query, candidate_k)
            vector_hits = await self._search_vector(conn, query_embedding, candidate_k)
            fused = fuse_rrf(bm25_hits, vector_hits, k=self._rrf_k, top_k=candidate_k)
            return rerank_hits(query, fused)[:top_k]

    async def is_healthy(self) -> bool:
        try:
            pool = await self._get_pool()
            async with pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            return True
        except Exception:
            return False

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
