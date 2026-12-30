"""Prometheus and topology adapters for STEA's real-observation intake."""
from __future__ import annotations
import csv, json, math, time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlencode
from urllib.request import Request, urlopen

@dataclass(frozen=True)
class PrometheusSeries:
    metric: dict[str, str]
    values: tuple[tuple[float, float], ...]

def _utc_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")

def fetch_prometheus_range(base_url: str, query: str, start: float, end: float, step: float,
                           *, timeout: float = 15.0, bearer_token: str | None = None) -> list[PrometheusSeries]:
    """Fetch one Prometheus range query using the standard HTTP API."""
    if not query.strip(): raise ValueError("PromQL query must not be empty")
    if not (math.isfinite(start) and math.isfinite(end) and start < end):
        raise ValueError("start and end must be finite with start < end")
    if not math.isfinite(step) or step <= 0 or timeout <= 0:
        raise ValueError("step and timeout must be positive and finite")
    url = base_url.rstrip("/") + "/api/v1/query_range?" + urlencode(
        {"query": query, "start": start, "end": end, "step": step})
    headers = {"Accept": "application/json"}
    if bearer_token: headers["Authorization"] = f"Bearer {bearer_token}"
    with urlopen(Request(url, headers=headers), timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {payload.get('error', 'unknown error')}")
    if payload.get("data", {}).get("resultType") != "matrix":
        raise ValueError("Prometheus query_range did not return a matrix")
    result = []
    for item in payload["data"].get("result", []):
        values = []
        for timestamp, value in item.get("values", []):
            try: ts, number = float(timestamp), float(value)
            except (TypeError, ValueError): continue
            if math.isfinite(ts) and math.isfinite(number): values.append((ts, number))
        result.append(PrometheusSeries(
            {str(k): str(v) for k, v in item.get("metric", {}).items()}, tuple(values)))
    return result

def load_directed_topology_csv(path: str | Path) -> dict[str, Any]:
    """Load an explicit caller,callee edge list; never infer edges from metrics."""
    edges, nodes = set(), set()
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"caller", "callee"}.issubset(reader.fieldnames):
            raise ValueError("topology CSV requires caller and callee columns")
        for row in reader:
            caller, callee = (row.get("caller") or "").strip(), (row.get("callee") or "").strip()
            if not caller or not callee: raise ValueError("topology contains an empty caller or callee")
            if caller == callee: raise ValueError("self edges are not supported by this adapter")
            edges.add((caller, callee)); nodes.update((caller, callee))
    if len(nodes) < 2 or not edges: raise ValueError("topology must contain at least two nodes and one edge")
    return {"nodes": sorted(nodes), "edges": sorted(edges), "direction": "caller_to_callee"}

def topology_descriptors(topology: dict[str, Any]) -> dict[str, float]:
    nodes, edges = list(topology["nodes"]), list(topology["edges"])
    out_degree, in_degree, edge_set = defaultdict(int), defaultdict(int), set()
    for caller, callee in edges:
        out_degree[caller] += 1; in_degree[callee] += 1; edge_set.add((caller, callee))
    degrees = [out_degree[node] + in_degree[node] for node in nodes]
    n, mean_degree = len(nodes), sum(degrees) / len(nodes)
    variance = sum((x - mean_degree) ** 2 for x in degrees) / n
    reciprocal = sum((v, u) in edge_set for u, v in edge_set) / max(1, len(edge_set))
    return {"topology_node_count": float(n), "topology_edge_count": float(len(edges)),
            "topology_density": float(len(edges) / (n * (n - 1))),
            "topology_degree_cv": float(math.sqrt(variance) / mean_degree) if mean_degree else 0.0,
            "topology_reciprocity": float(reciprocal)}

def align_prometheus_series(metric_series: dict[str, Iterable[PrometheusSeries]], *,
                            start: float, end: float, cadence_seconds: int,
                            expected_metrics: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Align metrics to UTC cadence buckets; preserve nulls and report missingness."""
    if cadence_seconds <= 0 or start >= end: raise ValueError("cadence_seconds must be positive and start < end")
    names = sorted(set(expected_metrics or metric_series.keys()) | set(metric_series))
    buckets = list(range(math.ceil(start / cadence_seconds) * cadence_seconds,
                         math.floor(end / cadence_seconds) * cadence_seconds + 1, cadence_seconds))
    if not buckets: raise ValueError("requested interval contains no cadence buckets")
    sums, counts = defaultdict(float), defaultdict(int)
    bucket_set = set(buckets)
    for name, series_list in metric_series.items():
        for series in series_list:
            for timestamp, value in series.values:
                bucket = int(round(timestamp / cadence_seconds) * cadence_seconds)
                if bucket in bucket_set: sums[(bucket, name)] += float(value); counts[(bucket, name)] += 1
    rows = []
    for bucket in buckets:
        values = {name: sums[(bucket, name)] / counts[(bucket, name)] if counts[(bucket, name)] else None
                  for name in names}
        missing = sum(value is None for value in values.values())
        rows.append({"timestamp": _utc_iso(bucket), "timestamp_epoch": bucket, "metrics": values,
                     "metric_count": len(names), "missing_metric_count": missing,
                     "missingness_rate": missing / len(names) if names else 1.0,
                     "observed_sample_count": sum(counts[(bucket, name)] for name in names)})
    return rows

def build_stea_observation_frame(metric_series: dict[str, Iterable[PrometheusSeries]],
                                 topology: dict[str, Any], *, start: float, end: float,
                                 cadence_seconds: int, provenance: dict[str, Any]) -> dict[str, Any]:
    """Create aligned, provenance-bearing records; labels and predictions remain absent."""
    required = {"prometheus_url", "query_map", "topology_source", "operator_family"}
    missing = required - set(provenance)
    if missing: raise ValueError(f"provenance missing required fields: {sorted(missing)}")
    if provenance["operator_family"] != "directed_load_aware":
        raise ValueError("this adapter currently supports directed_load_aware topology only")
    aligned = align_prometheus_series(metric_series, start=start, end=end,
        cadence_seconds=cadence_seconds, expected_metrics=provenance.get("expected_metrics"))
    descriptors, records = topology_descriptors(topology), []
    for row in aligned:
        records.append({"timestamp": row["timestamp"], "architecture_features": descriptors.copy(),
            "telemetry_features": row["metrics"].copy(),
            "quality": {"missingness_rate": row["missingness_rate"],
                        "observed_sample_count": row["observed_sample_count"],
                        "metric_count": row["metric_count"]},
            "outcome_label": None, "prediction_probabilities": None})
    return {"schema_version": "stea-observation-frame.v0.1", "created_at": _utc_iso(time.time()),
        "observer_frame": {"start": _utc_iso(start), "end": _utc_iso(end),
            "cadence_seconds": cadence_seconds, "operator_family": provenance["operator_family"],
            "missingness_policy": "preserve_null_and_report_rate",
            "topology_direction": topology["direction"]},
        "provenance": provenance, "topology": topology, "records": records,
        "limitations": ["Topology is supplied explicitly; metric co-occurrence is not used to infer dependencies.",
            "No outcome labels or model probabilities are fabricated.",
            "Attribution requires independently trained, validated architecture-only, telemetry-only and combined predictors.",
            "Predictive attribution is not causal attribution."]}

def write_observation_frame(payload: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
