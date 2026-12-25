"""Shared pytest fixtures for fastapi-rag-mcp-agent."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.ingestion.storage import InMemoryObjectStorage
from app.main import AppContainer, build_container, create_app
from app.providers.embeddings import HashEmbeddingProvider
from app.providers.llm import MockRAGLLMClient
from app.retrieval.memory_repo import InMemoryRetrievalRepository


@pytest.fixture
def in_memory_settings() -> Settings:
    return Settings(
        use_in_memory_backends=True,
        chunk_size_words=40,
        chunk_overlap_words=10,
        embedding_dim=384,
        rrf_k=60,
    )


@pytest.fixture
def app_container(in_memory_settings: Settings) -> AppContainer:
    return build_container(
        in_memory_settings,
        repository=InMemoryRetrievalRepository(rrf_k=in_memory_settings.rrf_k),
        storage=InMemoryObjectStorage(bucket="test-bucket"),
        embedder=HashEmbeddingProvider(dimension=in_memory_settings.embedding_dim),
        llm=MockRAGLLMClient(),
    )


@pytest.fixture
def test_app(in_memory_settings: Settings, app_container: AppContainer):
    app = create_app(in_memory_settings, container_override=app_container)
    app.state.container = app_container
    return app
