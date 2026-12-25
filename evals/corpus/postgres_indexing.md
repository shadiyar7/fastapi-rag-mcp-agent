# PostgreSQL Indexing Strategy (B-Tree, GIN, BRIN)

## Choosing the Right Index Type
Standard B-tree indexes handle equality lookups, range scans, and `ORDER BY` clauses on high-cardinality columns. GIN (Generalized Inverted Index) accelerates containment queries on `JSONB`, arrays, and `tsvector` full-text columns. BRIN (Block Range Index) stays orders of magnitude smaller than B-tree on append-only time-series tables whose physical insertion order correlates with `created_at`.

## Partial, Covering, and Query Plan Tuning
Partial indexes (`CREATE INDEX ... WHERE status = 'pending'`) keep queue and outbox scans tiny by excluding completed rows. Covering indexes add read-only columns via `INCLUDE (...)` to enable index-only scans without heap fetches. Always verify selectivity and buffer hits with `EXPLAIN (ANALYZE, BUFFERS)` before adding indexes in production.
