"""MCP 2.x server exposing search_docs, get_document_chunk, and ingest_status."""

from __future__ import annotations

import time
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from app.config import Settings, get_settings
from app.providers.embeddings import EmbeddingProvider, get_embedding_provider
from app.retrieval.memory_repo import InMemoryRetrievalRepository
from app.retrieval.pgvector_repo import PgVectorRepository
from app.retrieval.repository import RetrievalRepository


class RagMcpToolkit:
    """Shared async tool handlers callable directly in tests or via MCPServer."""

    def __init__(
        self,
        *,
        repository: RetrievalRepository,
        embedder: EmbeddingProvider,
    ) -> None:
        self._repo = repository
        self._embedder = embedder

    async def search_docs(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "vector", "bm25"] = "hybrid",
    ) -> dict[str, Any]:
        """Search indexed engineering documentation using hybrid RRF, vector, or BM25."""
        bounded_k = min(max(top_k, 1), 20)
        started = time.perf_counter()
        embedding = self._embedder.embed(query)
        hits = await self._repo.search(query, embedding, top_k=bounded_k, mode=mode)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        return {
            "query": query,
            "mode": mode,
            "latency_ms": elapsed_ms,
            "hits": [hit.model_dump() for hit in hits],
        }

    async def get_document_chunk(self, chunk_id: str) -> dict[str, Any]:
        """Retrieve exact text and S3/document metadata for a single chunk ID."""
        chunk = await self._repo.get_chunk(chunk_id)
        if chunk is None:
            return {"found": False, "chunk_id": chunk_id, "error": f"Chunk '{chunk_id}' not found"}
        return {"found": True, **chunk.model_dump()}

    async def ingest_status(self, document_id: str | None = None) -> dict[str, Any]:
        """Return ingestion status for all documents or a specific document_id."""
        docs = await self._repo.list_document_status(document_id)
        total_chunks = await self._repo.count_chunks()
        return {
            "total_documents": len(docs),
            "total_chunks": total_chunks,
            "documents": [doc.model_dump(mode="json") for doc in docs],
        }


def build_mcp_server(toolkit: RagMcpToolkit) -> MCPServer:
    """Create and configure an MCPServer instance registered with all 3 RAG tools."""
    server = MCPServer(
        name="fastapi-rag-mcp-agent",
        instructions=(
            "Use search_docs for hybrid BM25+vector documentation retrieval, "
            "get_document_chunk to inspect full cited chunks, and ingest_status "
            "to verify document indexing state."
        ),
    )

    @server.tool()
    async def search_docs(
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "vector", "bm25"] = "hybrid",
    ) -> dict[str, Any]:
        """Search indexed documentation via hybrid RRF (BM25 + pgvector HNSW)."""
        return await toolkit.search_docs(query=query, top_k=top_k, mode=mode)

    @server.tool()
    async def get_document_chunk(chunk_id: str) -> dict[str, Any]:
        """Fetch full text and provenance metadata for a specific chunk ID."""
        return await toolkit.get_document_chunk(chunk_id=chunk_id)

    @server.tool()
    async def ingest_status(document_id: str | None = None) -> dict[str, Any]:
        """Inspect ingestion status across indexed documents (or one document_id)."""
        return await toolkit.ingest_status(document_id=document_id)

    return server


def _create_default_repository(settings: Settings) -> RetrievalRepository:
    if settings.use_in_memory_backends:
        return InMemoryRetrievalRepository(rrf_k=settings.rrf_k)
    return PgVectorRepository(
        settings.asyncpg_dsn,
        embedding_dim=settings.embedding_dim,
        rrf_k=settings.rrf_k,
    )


def main() -> None:
    """Run the MCP server over stdio transport for MCP-compatible clients."""
    settings = get_settings()
    repo = _create_default_repository(settings)
    embedder = get_embedding_provider(settings)
    toolkit = RagMcpToolkit(repository=repo, embedder=embedder)
    server = build_mcp_server(toolkit)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
