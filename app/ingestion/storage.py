"""S3-compatible (AWS S3 / MinIO) and in-memory raw document object storage."""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from app.config import Settings


class ObjectStorage(Protocol):
    """Stores raw source documents alongside vector/FTS indexes."""

    backend_name: str

    async def put_text(self, key: str, content: str) -> str:
        """Persist raw UTF-8 text and return its ``s3://`` URI."""
        ...

    async def get_text(self, key: str) -> str | None:
        """Retrieve stored UTF-8 text or ``None`` if absent."""
        ...

    async def delete_object(self, key: str) -> bool:
        """Delete an object by key. Return ``True`` if an object was removed."""
        ...

    async def is_healthy(self) -> bool:
        """Check object storage reachability."""
        ...


class InMemoryObjectStorage:
    """In-memory object store for fast unit tests and offline evals."""

    backend_name = "memory-s3"

    def __init__(self, bucket: str = "rag-docs") -> None:
        self._bucket = bucket
        self._objects: dict[str, str] = {}

    async def put_text(self, key: str, content: str) -> str:
        self._objects[key] = content
        return f"s3://{self._bucket}/{key}"

    async def get_text(self, key: str) -> str | None:
        return self._objects.get(key)

    async def delete_object(self, key: str) -> bool:
        return self._objects.pop(key, None) is not None

    async def is_healthy(self) -> bool:
        return True


class S3ObjectStorage:
    """Lazy boto3 client compatible with AWS S3 and local MinIO containers."""

    backend_name = "s3"

    def __init__(self, settings: Settings) -> None:
        self._endpoint_url = settings.s3_endpoint_url or None
        self._access_key = settings.s3_access_key
        self._secret_key = settings.s3_secret_key
        self._region = settings.s3_region
        self._bucket = settings.s3_bucket
        self._client: Any | None = None
        self._bucket_ready = False

    def _get_client(self) -> Any:
        if self._client is None:
            import boto3

            self._client = boto3.client(
                "s3",
                endpoint_url=self._endpoint_url,
                aws_access_key_id=self._access_key,
                aws_secret_access_key=self._secret_key,
                region_name=self._region,
            )
        return self._client

    def _ensure_bucket_sync(self) -> None:
        if self._bucket_ready:
            return
        client = self._get_client()
        try:
            client.head_bucket(Bucket=self._bucket)
        except Exception:
            client.create_bucket(Bucket=self._bucket)
        self._bucket_ready = True

    def _put_sync(self, key: str, content: str) -> str:
        self._ensure_bucket_sync()
        self._get_client().put_object(
            Bucket=self._bucket,
            Key=key,
            Body=content.encode("utf-8"),
            ContentType="text/markdown; charset=utf-8",
        )
        return f"s3://{self._bucket}/{key}"

    def _get_sync(self, key: str) -> str | None:
        self._ensure_bucket_sync()
        try:
            resp = self._get_client().get_object(Bucket=self._bucket, Key=key)
            return str(resp["Body"].read().decode("utf-8"))
        except Exception:
            return None

    def _delete_sync(self, key: str) -> bool:
        self._ensure_bucket_sync()
        client = self._get_client()
        try:
            client.head_object(Bucket=self._bucket, Key=key)
        except Exception:
            return False
        client.delete_object(Bucket=self._bucket, Key=key)
        return True

    def _healthy_sync(self) -> bool:
        try:
            self._get_client().list_buckets()
            return True
        except Exception:
            return False

    async def put_text(self, key: str, content: str) -> str:
        return await asyncio.to_thread(self._put_sync, key, content)

    async def get_text(self, key: str) -> str | None:
        return await asyncio.to_thread(self._get_sync, key)

    async def delete_object(self, key: str) -> bool:
        return await asyncio.to_thread(self._delete_sync, key)

    async def is_healthy(self) -> bool:
        return await asyncio.to_thread(self._healthy_sync)
