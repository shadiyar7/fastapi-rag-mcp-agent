"""Unit tests for build_fts_tsquery, S3ObjectStorage, and OpenAI providers (mocked)."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from typing import Any

import pytest

from app.config import Settings
from app.ingestion.storage import S3ObjectStorage
from app.providers.embeddings import OpenAIEmbeddingProvider
from app.providers.llm import OpenAIRAGLLMClient
from app.retrieval.pgvector_repo import build_fts_tsquery
from app.schemas import SearchHit


def test_build_fts_tsquery_filters_dedups_and_caps_terms() -> None:
    q = "What is the best way to combine pgvector, tsvector, and pgvector in PostgreSQL?"
    assert build_fts_tsquery(q) == "best | way | combine | pgvector | tsvector | postgresql"
    assert build_fts_tsquery("the and or is at") == ""

    many_terms = " ".join(f"term{i}" for i in range(20))
    built = build_fts_tsquery(many_terms, max_terms=12).split(" | ")
    assert len(built) == 12
    assert built[0] == "term0"
    assert built[-1] == "term11"


class _FakeS3Client:
    def __init__(self) -> None:
        self.buckets: set[str] = set()
        self.objects: dict[tuple[str, str], bytes] = {}
        self.fail_list_buckets = False

    def head_bucket(self, *, Bucket: str) -> None:
        if Bucket not in self.buckets:
            raise RuntimeError("NoSuchBucket")

    def create_bucket(self, *, Bucket: str) -> None:
        self.buckets.add(Bucket)

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:  # noqa: ARG002
        self.objects[(Bucket, Key)] = Body

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise RuntimeError("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def head_object(self, *, Bucket: str, Key: str) -> None:
        if (Bucket, Key) not in self.objects:
            raise RuntimeError("NotFound")

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)

    def list_buckets(self) -> dict[str, list[dict[str, str]]]:
        if self.fail_list_buckets:
            raise RuntimeError("unreachable")
        return {"Buckets": [{"Name": b} for b in self.buckets]}


async def test_s3_object_storage_auto_creates_bucket_and_crud() -> None:
    cfg = Settings(
        s3_endpoint_url="http://127.0.0.1:4566",
        s3_bucket="test-bucket",
        s3_access_key="test",
        s3_secret_key="test",
    )
    storage = S3ObjectStorage(cfg)
    fake = _FakeS3Client()
    storage._client = fake

    assert await storage.is_healthy() is True

    uri = await storage.put_text("documents/a.md", "# Hello\nWorld")
    assert uri == "s3://test-bucket/documents/a.md"
    assert "test-bucket" in fake.buckets
    assert await storage.get_text("documents/a.md") == "# Hello\nWorld"
    assert await storage.get_text("documents/missing.md") is None

    assert await storage.delete_object("documents/a.md") is True
    assert await storage.delete_object("documents/a.md") is False

    fake.fail_list_buckets = True
    assert await storage.is_healthy() is False


def test_openai_embedding_provider_validation_happy_path_and_retry(monkeypatch) -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIEmbeddingProvider(api_key="")

    provider = OpenAIEmbeddingProvider(api_key="sk-test", dimension=3)
    assert provider.embed_batch([]) == []

    attempts = {"count": 0}

    def _create(**kwargs: Any) -> Any:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient 429")
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3]) for _ in kwargs["input"]]
        )

    monkeypatch.setattr("time.sleep", lambda _s: None)
    provider._client = SimpleNamespace(embeddings=SimpleNamespace(create=_create))

    vec = provider.embed("hello")
    assert vec == [0.1, 0.2, 0.3]
    assert attempts["count"] == 2


async def test_openai_rag_llm_client_validation_retry_citations_and_stream(monkeypatch) -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIRAGLLMClient(api_key="")

    client = OpenAIRAGLLMClient(api_key="sk-test")

    # Empty hits safely refuse without calling OpenAI.
    empty = client.synthesize("anything", [], "hybrid", 1.2)
    assert empty.grounded is False
    assert empty.citations == []

    attempts = {"count": 0}

    def _create(**_kwargs: Any) -> Any:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient 502")
        payload = {
            "answer": "HNSW needs no training phase.",
            "grounded": True,
            "cited_ids": ["doc-1:c0", "hallucinated:c9"],
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
        )

    monkeypatch.setattr("time.sleep", lambda _s: None)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
    )

    hit = SearchHit(
        chunk_id="doc-1:c0",
        document_id="doc-1",
        source_key="pgvector_hnsw.md",
        title="pgvector HNSW",
        section_heading="Overview",
        chunk_index=0,
        content="Unlike IVFFlat, HNSW requires no training phase.",
        score=0.91,
    )
    resp = client.synthesize("Does HNSW need training?", [hit], "hybrid", 2.5)
    assert attempts["count"] == 2
    assert resp.grounded is True
    assert resp.provider == "openai"
    # Hallucinated citation ID must be filtered out.
    assert [c.chunk_id for c in resp.citations] == ["doc-1:c0"]

    events = [
        ev
        async for ev in client.stream_synthesize("Does HNSW need training?", [hit], "hybrid", 2.5)
    ]
    assert events[0]["event"] == "retrieval"
    assert any(ev["event"] == "delta" for ev in events)
    assert events[-1]["event"] == "done"
