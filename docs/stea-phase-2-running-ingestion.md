# STEA Phase 2: running real-observation intake

The ingestion CLI turns a Prometheus range query and an explicitly supplied directed
caller-to-callee topology into a versioned STEA observation frame. It is read-only:
it queries metrics and writes a local JSON file; it does not change Prometheus,
deployments, alert rules, or service configuration.

## Install

```bash
python -m pip install -e '.[dev]'
```

## Prepare the topology

Create a CSV whose header is exactly `caller,callee`. Each row represents a
directed caller-to-callee dependency. Do not infer dependencies from metric
co-occurrence.

```csv
caller,callee
api,orders
orders,postgres
orders,inventory
```

## Run the ingestion

Supply one `--query NAME=PROMQL` argument per telemetry feature. Timestamps
must be ISO-8601 and include a timezone. The cadence controls both Prometheus
range-query step and observation-frame alignment.

```bash
export PROMETHEUS_BEARER_TOKEN='...'
python scripts/ingest_prometheus.py \
  --prometheus-url 'https://prometheus.example.com' \
  --topology-csv topology.csv \
  --start '2026-12-30T00:00:00Z' \
  --end '2026-12-30T01:00:00Z' \
  --cadence-seconds 60 \
  --query 'request_rate=sum(rate(http_requests_total[5m]))' \
  --query 'error_rate=sum(rate(http_requests_failed_total[5m]))' \
  --query 'p95_latency=histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket[5m])))' \
  --output stea-observations.json
```

The bearer token is read from the environment variable named by
`--token-env` (default: `PROMETHEUS_BEARER_TOKEN`). Do not place credentials
in PromQL, source files, topology CSVs, or committed configuration. For
Prometheus installations using other authentication schemes, use a secured
gateway or extend the adapter deliberately; this CLI currently supports
optional bearer-token authentication only.

## Output and evidence boundary

The output conforms to `schemas/stea-observation-frame.v0.1.schema.json`.
It contains UTC-aligned telemetry, null-preserving missingness information,
topology descriptors, query provenance, and the declared operator family.
It deliberately leaves `outcome_label` and `prediction_probabilities` null.
The frame is an intake artifact, not an STEA attribution result.

Before attribution, independently establish outcome labels and train/validate
architecture-only, telemetry-only, and combined predictors using leakage-safe,
matched splits. A predictive score difference is not causal attribution.
Topology is treated as static over the requested interval; changing topology
requires interval-specific snapshots and a separately specified protocol.

## Operational notes

- Start with low query cardinality and a bounded time window.
- Use PromQL expressions that return numeric range-vector samples.
- Confirm metric units and aggregation semantics before comparing services.
- The adapter averages all series samples for a named metric within each
  cadence bucket. If service-level identity must be retained, define and test
  an explicit label-preserving schema before aggregating.
- Missing samples remain null; they are not silently imputed.
- The CLI writes the requested output path and does not upload the frame.
