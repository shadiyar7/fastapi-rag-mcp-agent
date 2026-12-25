"""Automated retrieval ablation evaluator (BM25 vs Vector vs Hybrid RRF)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Literal

import httpx

from app.config import Settings
from app.ingestion.service import IngestionService
from app.ingestion.storage import InMemoryObjectStorage
from app.providers.embeddings import HashEmbeddingProvider
from app.retrieval.memory_repo import InMemoryRetrievalRepository
from app.schemas import IngestDocumentRequest, SearchMode

CORPUS_DIR = Path(__file__).parent / "corpus"
GOLDEN_PATH = Path(__file__).parent / "golden_dataset.json"
MODES: tuple[SearchMode, ...] = ("bm25", "vector", "hybrid")


def _title_from_markdown(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def _load_corpus() -> list[IngestDocumentRequest]:
    docs: list[IngestDocumentRequest] = []
    for path in sorted(CORPUS_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        docs.append(
            IngestDocumentRequest(
                source_key=path.name,
                title=_title_from_markdown(content, path.stem),
                content=content,
                tags=["engineering", "golden-corpus"],
            )
        )
    return docs


def _load_golden() -> list[dict[str, object]]:
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    return list(data)


def _compute_metrics(
    ranked_sources: list[str], relevant: set[str], k: int = 5
) -> tuple[float, float, float]:
    top_k = ranked_sources[:k]
    unique_hits = len(set(top_k) & relevant)
    recall = unique_hits / len(relevant) if relevant else 0.0

    mrr = 0.0
    for rank, source in enumerate(top_k, start=1):
        if source in relevant:
            mrr = 1.0 / rank
            break

    dcg = 0.0
    seen: set[str] = set()
    for rank, source in enumerate(top_k, start=1):
        if source in relevant and source not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(source)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    return recall, mrr, ndcg


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


async def run_memory_eval(top_k: int = 5) -> dict[SearchMode, dict[str, float]]:
    settings = Settings(use_in_memory_backends=True)
    repo = InMemoryRetrievalRepository(rrf_k=settings.rrf_k)
    storage = InMemoryObjectStorage()
    embedder = HashEmbeddingProvider(dimension=settings.embedding_dim)
    ingestion = IngestionService(
        repository=repo, storage=storage, embedder=embedder, settings=settings
    )

    for doc in _load_corpus():
        await ingestion.ingest(doc)

    golden = _load_golden()
    summary: dict[SearchMode, dict[str, float]] = {}

    for mode in MODES:
        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        latencies: list[float] = []

        for entry in golden:
            query = str(entry["query"])
            raw_rel = entry["relevant_sources"]
            relevant = {str(x) for x in raw_rel} if isinstance(raw_rel, list) else set()
            t0 = time.perf_counter()
            hits = await repo.search(query, embedder.embed(query), top_k=top_k, mode=mode)
            latencies.append((time.perf_counter() - t0) * 1000)

            r, m, n = _compute_metrics([h.source_key for h in hits], relevant, k=top_k)
            recalls.append(r)
            mrrs.append(m)
            ndcgs.append(n)

        summary[mode] = {
            "recall_at_k": round(sum(recalls) / len(recalls), 4),
            "mrr_at_k": round(sum(mrrs) / len(mrrs), 4),
            "ndcg_at_k": round(sum(ndcgs) / len(ndcgs), 4),
            "p50_ms": _percentile(latencies, 50),
            "p95_ms": _percentile(latencies, 95),
        }

    return summary


async def run_live_eval(base_url: str, top_k: int = 5) -> dict[SearchMode, dict[str, float]]:
    golden = _load_golden()
    corpus = _load_corpus()
    summary: dict[SearchMode, dict[str, float]] = {}

    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=15.0) as client:
        for doc in corpus:
            resp = await client.post("/api/v1/ingest", json=doc.model_dump())
            resp.raise_for_status()

        for mode in MODES:
            recalls: list[float] = []
            mrrs: list[float] = []
            ndcgs: list[float] = []
            latencies: list[float] = []

            for entry in golden:
                query = str(entry["query"])
                raw_rel = entry["relevant_sources"]
                relevant = {str(x) for x in raw_rel} if isinstance(raw_rel, list) else set()
                t0 = time.perf_counter()
                resp = await client.post(
                    "/api/v1/search",
                    json={"query": query, "top_k": top_k, "mode": mode},
                )
                resp.raise_for_status()
                latencies.append((time.perf_counter() - t0) * 1000)

                hits = resp.json()["hits"]
                r, m, n = _compute_metrics([str(h["source_key"]) for h in hits], relevant, k=top_k)
                recalls.append(r)
                mrrs.append(m)
                ndcgs.append(n)

            summary[mode] = {
                "recall_at_k": round(sum(recalls) / len(recalls), 4),
                "mrr_at_k": round(sum(mrrs) / len(mrrs), 4),
                "ndcg_at_k": round(sum(ndcgs) / len(ndcgs), 4),
                "p50_ms": _percentile(latencies, 50),
                "p95_ms": _percentile(latencies, 95),
            }

    return summary


def _print_table(
    mode_label: str,
    summary: dict[SearchMode, dict[str, float]],
    top_k: int,
    query_count: int,
) -> None:
    print(f"\n=== Retrieval Eval ({mode_label}, {query_count} golden queries, top_k={top_k}) ===")
    print(
        f"{'Mode':<10} {'Recall@' + str(top_k):<12} {'MRR@' + str(top_k):<10} "
        f"{'NDCG@' + str(top_k):<10} {'p50 ms':<9} {'p95 ms':<9}"
    )
    print("-" * 62)
    for mode in MODES:
        s = summary[mode]
        print(
            f"{mode:<10} {s['recall_at_k']:<12.4f} {s['mrr_at_k']:<10.4f} "
            f"{s['ndcg_at_k']:<10.4f} {s['p50_ms']:<9.2f} {s['p95_ms']:<9.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BM25 vs Vector vs Hybrid RRF retrieval.")
    parser.add_argument("--mode", choices=["memory", "live"], default="memory")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-recall", type=float, default=0.85)
    parser.add_argument("--min-mrr", type=float, default=0.70)
    args = parser.parse_args()

    mode: Literal["memory", "live"] = args.mode
    if mode == "live":
        summary = asyncio.run(run_live_eval(args.base_url, top_k=args.top_k))
    else:
        summary = asyncio.run(run_memory_eval(top_k=args.top_k))

    query_count = len(_load_golden())
    _print_table(mode, summary, args.top_k, query_count)

    hybrid = summary["hybrid"]
    if hybrid["recall_at_k"] < args.min_recall or hybrid["mrr_at_k"] < args.min_mrr:
        print(
            f"\nFAIL: hybrid metrics below threshold "
            f"(Recall@{args.top_k}={hybrid['recall_at_k']:.4f} < {args.min_recall}, "
            f"MRR@{args.top_k}={hybrid['mrr_at_k']:.4f} < {args.min_mrr})",
            file=sys.stderr,
        )
        raise SystemExit(1)

    print(
        f"\nPASS: hybrid Recall@{args.top_k}={hybrid['recall_at_k']:.4f} >= {args.min_recall}, "
        f"MRR@{args.top_k}={hybrid['mrr_at_k']:.4f} >= {args.min_mrr}"
    )


if __name__ == "__main__":
    main()
