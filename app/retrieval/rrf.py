"""Reciprocal Rank Fusion (RRF) and lightweight lexical tie-break reranking."""

from __future__ import annotations

import re

from app.schemas import SearchHit

_WORD_RE = re.compile(r"[a-z0-9_]+")


def fuse_rrf(
    bm25_hits: list[SearchHit],
    vector_hits: list[SearchHit],
    *,
    k: int = 60,
    top_k: int = 5,
) -> list[SearchHit]:
    """Combine lexical (BM25/FTS) and dense vector rankings using Reciprocal Rank Fusion."""
    merged: dict[str, SearchHit] = {}
    rrf_scores: dict[str, float] = {}

    for rank, hit in enumerate(bm25_hits, start=1):
        rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
        merged[hit.chunk_id] = hit.model_copy(update={"bm25_rank": rank})

    for rank, hit in enumerate(vector_hits, start=1):
        rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
        if hit.chunk_id in merged:
            merged[hit.chunk_id] = merged[hit.chunk_id].model_copy(update={"vector_rank": rank})
        else:
            merged[hit.chunk_id] = hit.model_copy(update={"vector_rank": rank})

    fused: list[SearchHit] = []
    for chunk_id, hit in merged.items():
        score = round(rrf_scores[chunk_id], 6)
        fused.append(hit.model_copy(update={"rrf_score": score, "score": score}))

    fused.sort(
        key=lambda h: (h.score, -(h.bm25_rank or 999), -(h.vector_rank or 999)), reverse=True
    )
    return fused[:top_k]


def rerank_hits(query: str, hits: list[SearchHit], *, boost: float = 0.008) -> list[SearchHit]:
    """Apply a deterministic lexical coverage bonus on top of RRF scores to break ties."""
    q_terms = {t for t in _WORD_RE.findall(query.lower()) if len(t) > 1}
    if not q_terms or not hits:
        return hits

    reranked: list[SearchHit] = []
    for hit in hits:
        haystack = f"{hit.title} {hit.section_heading} {hit.content}".lower()
        doc_terms = set(_WORD_RE.findall(haystack))
        coverage = len(q_terms & doc_terms) / len(q_terms)
        adjusted = round(hit.score + boost * coverage, 6)
        reranked.append(hit.model_copy(update={"score": adjusted}))

    reranked.sort(key=lambda h: h.score, reverse=True)
    return reranked
