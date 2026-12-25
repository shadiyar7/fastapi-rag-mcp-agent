# Kubernetes Liveness and Readiness Probes

## Liveness vs Readiness
Kubernetes uses `/health/live` to detect deadlocked processes that require a container restart. Liveness endpoints must stay lightweight and avoid querying external databases so a transient Redis outage does not trigger cascading pod restart loops.

## Readiness Semantics
The `/health/ready` probe determines whether a pod should receive Service traffic. It verifies critical dependencies such as PostgreSQL connectivity (`SELECT 1`), Redis (`PING`), and object storage reachability, returning HTTP `503 Service Unavailable` when dependencies fail so the load balancer cleanly shifts traffic to healthy replicas.
