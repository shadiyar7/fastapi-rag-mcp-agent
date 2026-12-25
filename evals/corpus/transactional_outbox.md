# Transactional Outbox Pattern

## Problem
Publishing directly to Apache Kafka after committing a PostgreSQL transaction introduces a dual-write bug: if the broker is unreachable or the process crashes between commit and publish, downstream consumers miss critical financial events permanently.

## Solution
Write domain changes and an `outbox_messages` row inside the exact same ACID database transaction. A background relay worker polls unpublished rows with `FOR UPDATE SKIP LOCKED`, publishes them to Kafka with the event ID as the message key, and marks `published_at`. Consumers stay idempotent by recording processed `event_id` values before applying state changes, routing poison messages to a dead-letter queue (DLQ).
