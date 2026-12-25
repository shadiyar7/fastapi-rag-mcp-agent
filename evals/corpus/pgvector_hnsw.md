# PostgreSQL pgvector HNSW Indexing

## Overview
PostgreSQL `pgvector` supports approximate nearest-neighbor search using Hierarchical Navigable Small World (HNSW) graphs created with `CREATE INDEX USING hnsw (embedding vector_cosine_ops)`. Unlike IVFFlat, HNSW requires no training phase and can be created on empty tables with strong recall-latency trade-offs.

## Hybrid Retrieval with tsvector
Dense embeddings capture semantic paraphrases, whereas PostgreSQL full-text search (`tsvector` with a GIN index and `websearch_to_tsquery`) excels at exact identifiers, SQL keywords, and error codes. Combining both rankings with Reciprocal Rank Fusion (`1 / (k + rank)`, default `k = 60`) avoids score-scale calibration problems between cosine similarity and `ts_rank_cd`.
