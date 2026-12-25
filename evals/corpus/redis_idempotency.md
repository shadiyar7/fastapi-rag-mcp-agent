# Redis Atomic Idempotency Keys

## Preventing Duplicate Work
Network retries cause clients to resubmit expensive POST requests such as LLM completions or payment captures. Passing an `Idempotency-Key` header lets the server deduplicate retries atomically using Redis `SET llmgw:idem:<key> <job_id> EX 3600 NX` (`When.NotExists` in `StackExchange.Redis`).

## Save-Before-Enqueue Ordering
In async worker architectures backed by bounded `Channel<T>` queues, always persist the `Queued` job status record *before* calling `TryWrite`. Otherwise a fast background worker can complete the job before the HTTP thread finishes persisting `Queued`, silently overwriting `Completed` back to `Queued`.
