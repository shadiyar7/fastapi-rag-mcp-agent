# Polly v8 Resilience Pipelines for LLM Gateways

## Pipeline Ordering
Production LLM integrations layer resilience strategies from outer to inner: a `TokenBucketRateLimiter` protects upstream quotas, exponential retry with jitter absorbs transient HTTP `429` and `5xx` errors (honoring upstream `Retry-After` headers), a circuit breaker isolates failing providers (`0=Closed`, `1=HalfOpen`, `2=Open`), and a per-attempt timeout bounds tail latency.

## Streaming Safety
For Server-Sent Events (SSE) and SignalR streams, wrap only stream acquisition and the first chunk inside Polly. Never wrap the entire `await foreach` loop in retry policies, otherwise a mid-stream disconnect restarts generation from token one and splices duplicate tokens into the client response.
