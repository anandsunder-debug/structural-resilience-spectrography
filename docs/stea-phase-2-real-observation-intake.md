# STEA Phase 2 — real-observation intake

## Scope
This phase adds a read-only Prometheus range-query adapter and explicit directed
topology ingestion. It creates an observer-frame JSON payload with aligned UTC
cadence buckets, structural descriptors, telemetry values, missingness and
source provenance.

It does not train or deploy predictors, invent labels, infer dependency edges
from metric co-occurrence, or perform remediation. The existing STEA evaluator
still requires matched, independently generated probability predictions from
architecture-only, telemetry-only and combined models.

## Inputs
1. A Prometheus base URL and PromQL query per metric family.
2. A caller/callee CSV topology with caller,callee columns.
3. A fixed UTC start/end interval and cadence.
4. Provenance: Prometheus URL, query map, topology source and declared operator
   family. This version accepts only directed_load_aware.

Example topology CSV:
~~~csv
caller,callee
checkout,orders
orders,inventory
orders,postgres
~~~

## Python usage
~~~python
from srs.prometheus_adapter import (
    fetch_prometheus_range, load_directed_topology_csv,
    build_stea_observation_frame, write_observation_frame,
)
queries = {
    "latency_seconds": 'rate(http_request_duration_seconds_sum[5m]) / rate(http_request_duration_seconds_count[5m])',
    "request_rate": 'sum by (service) (rate(http_requests_total[5m]))',
    "error_rate": 'sum(rate(http_requests_total{status=~"5.."}[5m])) / sum(rate(http_requests_total[5m]))',
}
series = {name: fetch_prometheus_range(PROMETHEUS_URL, query, START_EPOCH, END_EPOCH, 30)
          for name, query in queries.items()}
topology = load_directed_topology_csv("service-edges.csv")
frame = build_stea_observation_frame(series, topology, start=START_EPOCH, end=END_EPOCH,
    cadence_seconds=30, provenance={"prometheus_url": PROMETHEUS_URL, "query_map": queries,
    "topology_source": "service-edges.csv", "operator_family": "directed_load_aware",
    "expected_metrics": list(queries)})
write_observation_frame(frame, "stea-observation-frame.json")
~~~

Use read-only Prometheus credentials. Do not commit tokens; pass bearer_token
from an environment or secret manager. Review PromQL for units, cardinality and
query cost. The adapter averages observed series values per cadence bucket.
Missing values remain null and are counted; there is no implicit forward-fill.

## Output and quality
Each record contains UTC timestamp, architecture descriptors (node/edge count,
density, degree CV, reciprocity), aligned telemetry values, missingness and
observed sample count. Outcome labels and prediction probabilities remain null
until supplied by a separately validated outcome/model pipeline.

## Validation and next gate
Run python -m pytest -q. Before real STEA attribution:
- verify PromQL units, labels, aggregation and histogram semantics;
- confirm topology against an authoritative dependency source;
- align topology snapshots to telemetry (this version assumes static topology);
- define an independently observable outcome and prediction horizon;
- train all three model families using time-ordered, service/group-disjoint
  splits and avoid future-telemetry leakage;
- report coverage, missingness, calibration and grouped/time-block uncertainty.

No live Prometheus endpoint is configured, so CI uses deterministic fixtures.
