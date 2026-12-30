# STEA service-level observation frame v0.2

## Why this extension exists

The v0.1 adapter averaged all Prometheus series for a named metric, which discarded service identity. The v0.2 service-level mode preserves the service label and emits one row per topology service per UTC cadence bucket.

## Run

Use the existing CLI with `--service-level`. The default label name is `service`; set `--service-label` if the Prometheus metric uses another label.

```bash
python scripts/ingest_prometheus.py \
  --prometheus-url 'https://prometheus.example' \
  --topology-csv topology.csv \
  --start '2026-12-30T00:00:00Z' \
  --end '2026-12-30T01:00:00Z' \
  --cadence-seconds 60 \
  --query 'request_rate=sum by (service) (rate(http_requests_total[5m]))' \
  --query 'p95_latency=histogram_quantile(0.95, sum by (service,le) (rate(http_request_duration_seconds_bucket[5m])))' \
  --service-level --service-label service \
  --output stea-service-observations.json
```

Every returned series must contain the configured service label, and every service value must exist in the explicit topology CSV. The adapter does not guess service identity from instance names or metric co-occurrence. It averages only within the same service, metric and cadence bucket. Topology services with no metric samples are retained with null telemetry values and explicit missingness.

## Service-local architecture features

For each topology node, v0.2 calculates directed in-degree, out-degree, total distinct neighbour count, upstream/downstream counts, reciprocal downstream fraction, and degree fraction. These are descriptors of the supplied directed graph, not causal effects or learned structural embeddings.

## Evidence boundary

- The topology is static over the selected interval. For changing dependencies, split the interval by topology version and record each snapshot separately.
- Prometheus label cardinality and label semantics must be reviewed before running against production.
- Outcome labels and prediction probabilities remain null. Independent labels and leakage-safe model training are still required.
- v0.2 does not automatically infer dependency edges, map arbitrary Kubernetes labels to service names, or establish causality.
- v0.1 remains available for backward compatibility; use v0.2 only with `--service-level`.

The schema is `schemas/stea-observation-frame.v0.2.schema.json`.
