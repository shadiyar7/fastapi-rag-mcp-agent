# Kafka Dead-Letter Queue and Poison-Pill Patterns

## Non-Blocking Retries with Retry Topics
Blocking a Kafka consumer partition while retrying a failing message stalls every healthy event behind it. Instead, route transient failures to tiered retry topics (`orders.retry.30s`, `orders.retry.5m`) and reserve a terminal dead-letter queue (`orders.dlq`) for non-retriable schema violations or poison-pill payloads. Attach diagnostic headers (`x-original-topic`, `x-exception-class`, `x-attempt-count`) so operators can triage and replay deterministically.

## Consumer Idempotency and Offset Commits
Because Kafka delivers at-least-once semantics across consumer rebalances, handlers must deduplicate using a unique `event_id` persisted in a transactional inbox table. Commit consumer offsets only after the database transaction or retry-topic publish succeeds so crashes never silently drop events.
