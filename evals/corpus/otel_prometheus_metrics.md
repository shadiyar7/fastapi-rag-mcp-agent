# OpenTelemetry and Prometheus Metrics Design

## Histograms, Counters, and Latency Quantiles
Instrument services with OpenTelemetry meters exported to Prometheus using monotonic counters for request totals and rejections, and explicit histogram bucket boundaries aligned to service SLOs. Compute error rates and tail latency with `rate(http_server_request_duration_seconds_bucket[5m])` and `histogram_quantile(0.95, ...)` in Grafana dashboards rather than averaging pre-aggregated summaries across pods.

## Avoiding High-Cardinality Label Explosions
Never attach unbounded identifiers such as `user_id`, `request_id`, or raw SQL text as Prometheus metric labels, because every unique label tuple allocates a new time series in TSDB memory. Restrict labels to low-cardinality dimensions (`route`, `method`, `status_class`, `provider`, `mode`) and put high-cardinality correlation IDs into structured logs and distributed traces.
