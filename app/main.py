"""FastAPI application exposing hybrid RAG search, S3/MinIO ingestion, and health probes."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import Settings, get_settings
from app.ingestion.service import IngestionService
from app.ingestion.storage import InMemoryObjectStorage, ObjectStorage, S3ObjectStorage
from app.middleware import ApiKeyAuthMiddleware, CorrelationIdMiddleware
from app.providers.embeddings import EmbeddingProvider, get_embedding_provider
from app.providers.llm import RAGLLMClient, format_sse_event, get_llm_client
from app.retrieval.memory_repo import InMemoryRetrievalRepository
from app.retrieval.pgvector_repo import PgVectorRepository
from app.retrieval.repository import RetrievalRepository
from app.schemas import (
    ChunkDetailResponse,
    IngestDocumentRequest,
    IngestDocumentResponse,
    IngestStatusResponse,
    RagQueryRequest,
    RagQueryResponse,
    SearchRequest,
    SearchResponse,
)


@dataclass
class AppContainer:
    """Runtime dependencies stored on ``app.state``."""

    settings: Settings
    repository: RetrievalRepository
    storage: ObjectStorage
    embedder: EmbeddingProvider
    llm: RAGLLMClient
    ingestion: IngestionService


def build_container(
    settings: Settings,
    *,
    repository: RetrievalRepository | None = None,
    storage: ObjectStorage | None = None,
    embedder: EmbeddingProvider | None = None,
    llm: RAGLLMClient | None = None,
) -> AppContainer:
    """Construct runtime container using Postgres/S3 or in-memory backends."""
    if repository is None:
        repository = (
            InMemoryRetrievalRepository(rrf_k=settings.rrf_k)
            if settings.use_in_memory_backends
            else PgVectorRepository(
                settings.asyncpg_dsn,
                embedding_dim=settings.embedding_dim,
                rrf_k=settings.rrf_k,
            )
        )
    if storage is None:
        storage = (
            InMemoryObjectStorage(bucket=settings.s3_bucket)
            if settings.use_in_memory_backends
            else S3ObjectStorage(settings)
        )
    active_embedder = embedder or get_embedding_provider(settings)
    active_llm = llm or get_llm_client(settings)
    ingestion = IngestionService(
        repository=repository,
        storage=storage,
        embedder=active_embedder,
        settings=settings,
    )
    return AppContainer(
        settings=settings,
        repository=repository,
        storage=storage,
        embedder=active_embedder,
        llm=active_llm,
        ingestion=ingestion,
    )


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning the initialized application container."""
    container: AppContainer = request.app.state.container
    return container


def create_app(
    settings: Settings | None = None,
    *,
    container_override: AppContainer | None = None,
) -> FastAPI:
    """Create configured FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = container_override or build_container(cfg)
        app.state.container = container
        await container.repository.init_schema()
        try:
            yield
        finally:
            await container.repository.close()

    app = FastAPI(
        title="FastAPI Hybrid RAG & MCP Agent",
        description=(
            "Production-style hybrid RAG (PostgreSQL pgvector HNSW + FTS tsvector via RRF), "
            "idempotent S3/MinIO ingestion, grounded citations, and official MCP 2.x server."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(ApiKeyAuthMiddleware, settings=cfg)
    app.add_middleware(CorrelationIdMiddleware)

    @app.get("/health/live", tags=["Operations"])
    async def liveness_probe() -> dict[str, str]:
        return {"status": "live"}

    @app.get("/health/ready", tags=["Operations"])
    async def readiness_probe(
        container: AppContainer = Depends(get_container),  # noqa: B008
    ) -> JSONResponse:
        db_ok = await container.repository.is_healthy()
        storage_ok = await container.storage.is_healthy()
        ready = db_ok and storage_ok
        return JSONResponse(
            status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "ready" if ready else "not_ready",
                "repositoryBackend": container.repository.backend_name,
                "repositoryHealthy": db_ok,
                "storageBackend": container.storage.backend_name,
                "storageHealthy": storage_ok,
            },
        )

    @app.get("/health", tags=["Operations"])
    async def health_summary(
        container: AppContainer = Depends(get_container),  # noqa: B008
    ) -> dict[str, object]:
        docs = await container.repository.list_document_status()
        chunks = await container.repository.count_chunks()
        return {
            "status": "ok",
            "service": "fastapi-rag-mcp-agent",
            "llmProvider": container.llm.provider_name,
            "embeddingProvider": container.settings.embedding_provider,
            "repositoryBackend": container.repository.backend_name,
            "storageBackend": container.storage.backend_name,
            "documents": len(docs),
            "chunks": chunks,
        }

    @app.post(
        "/api/v1/ingest",
        response_model=IngestDocumentResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Ingestion"],
    )
    async def ingest_document(
        payload: IngestDocumentRequest,
        container: AppContainer = Depends(get_container),  # noqa: B008
    ) -> IngestDocumentResponse:
        return await container.ingestion.ingest(payload)

    @app.get("/api/v1/ingest/status", response_model=IngestStatusResponse, tags=["Ingestion"])
    async def ingest_status(
        container: AppContainer = Depends(get_container),  # noqa: B008
    ) -> IngestStatusResponse:
        docs = await container.repository.list_document_status()
        total_chunks = await container.repository.count_chunks()
        return IngestStatusResponse(
            total_documents=len(docs),
            total_chunks=total_chunks,
            documents=docs,
        )

    @app.get(
        "/api/v1/ingest/{document_id}", response_model=IngestStatusResponse, tags=["Ingestion"]
    )
    async def ingest_status_by_id(
        document_id: str,
        container: AppContainer = Depends(get_container),  # noqa: B008
    ) -> IngestStatusResponse:
        docs = await container.repository.list_document_status(document_id=document_id)
        if not docs:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found",
            )
        return IngestStatusResponse(
            total_documents=1,
            total_chunks=docs[0].chunk_count,
            documents=docs,
        )

    @app.delete("/api/v1/documents/{document_id}", tags=["Ingestion"])
    async def delete_document(
        document_id: str,
        container: AppContainer = Depends(get_container),  # noqa: B008
    ) -> dict[str, object]:
        deleted = await container.ingestion.delete_document(document_id)
        if deleted is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found",
            )
        return {
            "deleted": True,
            "document_id": deleted.document_id,
            "source_key": deleted.source_key,
            "s3_uri": deleted.s3_uri,
        }

    @app.post("/api/v1/search", response_model=SearchResponse, tags=["Retrieval"])
    async def search_documents(
        payload: SearchRequest,
        container: AppContainer = Depends(get_container),  # noqa: B008
    ) -> SearchResponse:
        started = time.perf_counter()
        embedding = container.embedder.embed(payload.query)
        hits = await container.repository.search(
            payload.query,
            embedding,
            top_k=payload.top_k,
            mode=payload.mode,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        return SearchResponse(
            query=payload.query,
            mode=payload.mode,
            latency_ms=elapsed_ms,
            hits=hits,
        )

    @app.get(
        "/api/v1/chunks/{chunk_id}",
        response_model=ChunkDetailResponse,
        tags=["Retrieval"],
    )
    async def get_chunk_detail(
        chunk_id: str,
        container: AppContainer = Depends(get_container),  # noqa: B008
    ) -> ChunkDetailResponse:
        chunk = await container.repository.get_chunk(chunk_id)
        if chunk is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Chunk '{chunk_id}' not found",
            )
        return chunk

    @app.post("/api/v1/query", response_model=RagQueryResponse, tags=["RAG"])
    async def query_rag(
        payload: RagQueryRequest,
        container: AppContainer = Depends(get_container),  # noqa: B008
    ) -> RagQueryResponse:
        started = time.perf_counter()
        embedding = container.embedder.embed(payload.question)
        hits = await container.repository.search(
            payload.question,
            embedding,
            top_k=payload.top_k,
            mode=payload.mode,
        )
        retrieval_ms = round((time.perf_counter() - started) * 1000, 3)
        return container.llm.synthesize(
            question=payload.question,
            hits=hits,
            mode=payload.mode,
            retrieval_latency_ms=retrieval_ms,
        )

    @app.post("/api/v1/query/stream", tags=["RAG"])
    async def query_rag_stream(
        payload: RagQueryRequest,
        container: AppContainer = Depends(get_container),  # noqa: B008
    ) -> StreamingResponse:
        started = time.perf_counter()
        embedding = container.embedder.embed(payload.question)
        hits = await container.repository.search(
            payload.question,
            embedding,
            top_k=payload.top_k,
            mode=payload.mode,
        )
        retrieval_ms = round((time.perf_counter() - started) * 1000, 3)

        async def event_generator() -> AsyncIterator[str]:
            async for item in container.llm.stream_synthesize(
                question=payload.question,
                hits=hits,
                mode=payload.mode,
                retrieval_latency_ms=retrieval_ms,
            ):
                event_name = str(item["event"])
                event_data = item["data"]
                assert isinstance(event_data, dict)
                yield format_sse_event(event_name, event_data)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
