"""End-to-end ASGI tests for FastAPI hybrid RAG endpoints, citations, probes, and auth."""

from __future__ import annotations

from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.ingestion.storage import InMemoryObjectStorage
from app.main import build_container, create_app
from app.providers.embeddings import HashEmbeddingProvider
from app.providers.llm import MockRAGLLMClient
from app.retrieval.memory_repo import InMemoryRetrievalRepository


async def test_api_ingest_search_chunk_and_grounded_query(test_app) -> None:
    async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
        live = await client.get("/health/live", headers={"X-Request-Id": "req-123"})
        assert live.status_code == 200
        assert live.headers["X-Request-Id"] == "req-123"

        ready = await client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"

        # Empty corpus query should gracefully refuse instead of hallucinating.
        empty_q = await client.post("/api/v1/query", json={"question": "Unknown topic?"})
        assert empty_q.status_code == 200
        assert empty_q.json()["grounded"] is False
        assert empty_q.json()["citations"] == []

        payload = {
            "source_key": "polly.md",
            "title": "Polly v8",
            "content": (
                "# Resilience\n"
                "Polly v8 wraps stream acquisition and the first chunk only to avoid "
                "spliced duplicate tokens during SSE disconnects."
            ),
            "tags": ["dotnet"],
        }
        ingest1 = await client.post("/api/v1/ingest", json=payload)
        assert ingest1.status_code == 201
        assert ingest1.json()["deduplicated"] is False
        doc_id = ingest1.json()["document_id"]

        ingest2 = await client.post("/api/v1/ingest", json=payload)
        assert ingest2.status_code == 201
        assert ingest2.json()["deduplicated"] is True
        assert ingest2.json()["document_id"] == doc_id

        search = await client.post(
            "/api/v1/search",
            json={"query": "duplicate tokens SSE disconnects", "top_k": 3, "mode": "hybrid"},
        )
        assert search.status_code == 200
        hits = search.json()["hits"]
        assert len(hits) == 1
        chunk_id = hits[0]["chunk_id"]

        chunk = await client.get(f"/api/v1/chunks/{chunk_id}")
        assert chunk.status_code == 200
        assert chunk.json()["source_key"] == "polly.md"

        missing = await client.get("/api/v1/chunks/does-not-exist")
        assert missing.status_code == 404

        rag = await client.post(
            "/api/v1/query",
            json={"question": "How does Polly v8 handle SSE disconnects?", "mode": "hybrid"},
        )
        assert rag.status_code == 200
        data = rag.json()
        assert data["grounded"] is True
        assert data["citations"][0]["chunk_id"] == chunk_id

        status_resp = await client.get(f"/api/v1/ingest/{doc_id}")
        assert status_resp.status_code == 200
        assert status_resp.json()["total_documents"] == 1


async def test_api_key_auth_middleware() -> None:
    cfg = Settings(
        use_in_memory_backends=True,
        require_api_key=True,
        api_keys_csv="tenant-secret-1:acme",
    )
    container = build_container(
        cfg,
        repository=InMemoryRetrievalRepository(),
        storage=InMemoryObjectStorage(),
        embedder=HashEmbeddingProvider(),
        llm=MockRAGLLMClient(),
    )
    app = create_app(cfg, container_override=container)
    app.state.container = container

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Health endpoints stay public for K8s probes.
        assert (await client.get("/health/live")).status_code == 200

        unauth = await client.post("/api/v1/search", json={"query": "anything"})
        assert unauth.status_code == 401

        authed = await client.post(
            "/api/v1/search",
            json={"query": "anything"},
            headers={"X-Api-Key": "tenant-secret-1"},
        )
        assert authed.status_code == 200
        assert authed.headers["X-Tenant-Id"] == "acme"
