"""Embedding providers with a deterministic zero-download default for Docker and CI."""

from __future__ import annotations

import hashlib
import math
import re
import time
from typing import Any, Protocol

from app.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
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
        "use",
    }
)


class EmbeddingProvider(Protocol):
    """Interface for text-to-vector embedding providers."""

    dimension: int

    def embed(self, text: str) -> list[float]:
        """Encode a single text string into a normalized dense vector."""
        ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of texts into normalized dense vectors."""
        ...


class HashEmbeddingProvider:
    """Deterministic feature-hashing embeddings over tokens, bigrams, and char n-grams."""

    def __init__(self, dimension: int = 384) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]
        if not tokens:
            return vec

        features: list[tuple[str, float]] = [(f"tok:{t}", 2.5) for t in tokens]
        for idx in range(len(tokens) - 1):
            features.append((f"bi:{tokens[idx]}_{tokens[idx + 1]}", 1.5))

        for token in tokens:
            if len(token) >= 3:
                for i in range(len(token) - 2):
                    features.append((f"c3:{token[i : i + 3]}", 0.6))
            if len(token) >= 4:
                for i in range(len(token) - 3):
                    features.append((f"c4:{token[i : i + 4]}", 0.6))

        for feature, weight in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[slot] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class OpenAIEmbeddingProvider:
    """Lazy OpenAI-compatible embeddings client (optional 'providers' extra)."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dimension: int = 384,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self.dimension = dimension
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        return self._client

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                response = self._get_client().embeddings.create(
                    model=self._model,
                    input=texts,
                    dimensions=self.dimension,
                )
                return [list(item.embedding) for item in response.data]
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(0.25 * (2 ** (attempt - 1)))
        assert last_err is not None
        raise last_err

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]


def get_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Create the configured embedding provider."""
    if settings.embedding_provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
            base_url=settings.openai_base_url,
            dimension=settings.embedding_dim,
        )
    return HashEmbeddingProvider(dimension=settings.embedding_dim)
