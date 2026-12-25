"""Grounded RAG answer synthesizer with deterministic mock and lazy OpenAI providers."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from typing import Any, Protocol

from app.config import Settings
from app.schemas import Citation, RagQueryResponse, SearchHit, SearchMode

_WORD_RE = re.compile(r"[a-z0-9_]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_STREAM_TOKEN_RE = re.compile(r"\S+\s*")


def format_sse_event(event: str, data: dict[str, object]) -> str:
    """Format a single Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _emit_stream_events(response: RagQueryResponse) -> AsyncIterator[dict[str, object]]:
    """Yield ``retrieval``, token-by-token ``delta``, and final ``done`` events."""

    async def _gen() -> AsyncIterator[dict[str, object]]:
        yield {
            "event": "retrieval",
            "data": {
                "mode": response.mode,
                "retrieval_latency_ms": response.retrieval_latency_ms,
                "citations": [c.model_dump() for c in response.citations],
            },
        }
        tokens = _STREAM_TOKEN_RE.findall(response.answer)
        for token in tokens:
            yield {"event": "delta", "data": {"text": token}}
            await asyncio.sleep(0)
        yield {
            "event": "done",
            "data": {
                "grounded": response.grounded,
                "provider": response.provider,
                "retrieval_latency_ms": response.retrieval_latency_ms,
                "generation_latency_ms": response.generation_latency_ms,
            },
        }

    return _gen()


class RAGLLMClient(Protocol):
    """Synthesizes grounded answers strictly from retrieved document chunks."""

    provider_name: str

    def synthesize(
        self,
        question: str,
        hits: list[SearchHit],
        mode: SearchMode,
        retrieval_latency_ms: float,
    ) -> RagQueryResponse:
        """Generate a grounded answer with verifiable chunk citations."""
        ...

    def stream_synthesize(
        self,
        question: str,
        hits: list[SearchHit],
        mode: SearchMode,
        retrieval_latency_ms: float,
    ) -> AsyncIterator[dict[str, object]]:
        """Stream retrieval citations, token deltas, and final grounding metadata."""
        ...


def _best_sentence(question: str, text: str) -> str:
    q_terms = set(_WORD_RE.findall(question.lower()))
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.replace("\n", " ")) if s.strip()]
    if not sentences:
        return text.strip()[:220]
    scored = sorted(
        sentences,
        key=lambda s: len(q_terms & set(_WORD_RE.findall(s.lower()))),
        reverse=True,
    )
    return scored[0][:240]


class MockRAGLLMClient:
    """Deterministic zero-key synthesizer that cites retrieved chunks verbatim."""

    provider_name = "mock"

    def synthesize(
        self,
        question: str,
        hits: list[SearchHit],
        mode: SearchMode,
        retrieval_latency_ms: float,
    ) -> RagQueryResponse:
        started = time.perf_counter()
        if not hits:
            elapsed = round((time.perf_counter() - started) * 1000, 3)
            return RagQueryResponse(
                question=question,
                answer=(
                    "I could not find relevant context in the indexed knowledge base to answer "
                    "this question safely."
                ),
                grounded=False,
                provider=self.provider_name,
                mode=mode,
                citations=[],
                retrieval_latency_ms=retrieval_latency_ms,
                generation_latency_ms=elapsed,
            )

        citations: list[Citation] = []
        evidence_lines: list[str] = []
        for hit in hits[:3]:
            quote = _best_sentence(question, hit.content)
            citations.append(
                Citation(
                    document_id=hit.document_id,
                    chunk_id=hit.chunk_id,
                    source_key=hit.source_key,
                    title=hit.title,
                    section_heading=hit.section_heading,
                    chunk_index=hit.chunk_index,
                    quote=quote,
                )
            )
            evidence_lines.append(f"[{hit.source_key}#{hit.chunk_index}] {quote}")

        answer = "Based on the retrieved documentation: " + " ".join(evidence_lines)
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        return RagQueryResponse(
            question=question,
            answer=answer,
            grounded=True,
            provider=self.provider_name,
            mode=mode,
            citations=citations,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=elapsed,
        )

    async def stream_synthesize(
        self,
        question: str,
        hits: list[SearchHit],
        mode: SearchMode,
        retrieval_latency_ms: float,
    ) -> AsyncIterator[dict[str, object]]:
        response = self.synthesize(question, hits, mode, retrieval_latency_ms)
        async for event in _emit_stream_events(response):
            yield event


class OpenAIRAGLLMClient:
    """Lazy OpenAI-compatible structured synthesizer with exponential backoff."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        return self._client

    def synthesize(
        self,
        question: str,
        hits: list[SearchHit],
        mode: SearchMode,
        retrieval_latency_ms: float,
    ) -> RagQueryResponse:
        if not hits:
            return MockRAGLLMClient().synthesize(question, hits, mode, retrieval_latency_ms)

        context_blocks = [
            f"CHUNK_ID={h.chunk_id} SOURCE={h.source_key}#{h.chunk_index}\n{h.content}"
            for h in hits[:5]
        ]
        prompt = (
            "Answer the question using ONLY the provided chunks. If insufficient, set "
            'grounded=false. Return JSON: {"answer": str, "grounded": bool, "cited_ids": [str]}.\n'
            f"Question: {question}\n\n" + "\n---\n".join(context_blocks)
        )

        started = time.perf_counter()
        last_err: Exception | None = None
        raw = ""
        for attempt in range(1, 4):
            try:
                completion = self._get_client().chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": "Respond with strictly valid JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
                raw = str(completion.choices[0].message.content)
                break
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(0.25 * (2 ** (attempt - 1)))
        if not raw:
            assert last_err is not None
            raise last_err

        data = json.loads(raw)
        cited_ids = {str(cid) for cid in data.get("cited_ids", [])}
        hit_map = {h.chunk_id: h for h in hits}
        citations = [
            Citation(
                document_id=hit_map[cid].document_id,
                chunk_id=cid,
                source_key=hit_map[cid].source_key,
                title=hit_map[cid].title,
                section_heading=hit_map[cid].section_heading,
                chunk_index=hit_map[cid].chunk_index,
                quote=_best_sentence(question, hit_map[cid].content),
            )
            for cid in cited_ids
            if cid in hit_map
        ]
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        return RagQueryResponse(
            question=question,
            answer=str(data.get("answer", "")),
            grounded=bool(data.get("grounded", bool(citations))),
            provider=self.provider_name,
            mode=mode,
            citations=citations,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=elapsed,
        )

    async def stream_synthesize(
        self,
        question: str,
        hits: list[SearchHit],
        mode: SearchMode,
        retrieval_latency_ms: float,
    ) -> AsyncIterator[dict[str, object]]:
        """Run structured JSON grounding in a worker thread, then stream verified events."""
        response = await asyncio.to_thread(
            self.synthesize,
            question,
            hits,
            mode,
            retrieval_latency_ms,
        )
        async for event in _emit_stream_events(response):
            yield event


def get_llm_client(settings: Settings) -> RAGLLMClient:
    """Create the configured RAG LLM synthesizer."""
    if settings.llm_provider == "openai":
        return OpenAIRAGLLMClient(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
        )
    return MockRAGLLMClient()
