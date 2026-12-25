# Redis Distributed Rate Limiting with Lua

## Atomic Sliding-Window Execution
Check-then-increment calls across separate Redis round-trips introduce race conditions under concurrent burst traffic. Implement distributed sliding-window or token-bucket limits inside a single Redis Lua script executed via `EVALSHA` so reads, expirations, and decrements run atomically on the single-threaded event loop. Key buckets by tenant ID and route template to isolate noisy neighbors.

## Client Feedback and Graceful Fail-Open
When a caller exceeds its quota, return HTTP `429 Too Many Requests` with a computed `Retry-After` header derived from the oldest entry in the sorted set (`ZRANGEBYSCORE` / `ZCARD`). Define explicit degraded behavior when Redis itself times out: latency-sensitive gateways may fail open with local in-process caps while billing-critical endpoints fail closed.
