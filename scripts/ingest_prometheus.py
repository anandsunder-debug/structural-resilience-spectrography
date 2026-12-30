"""CLI for creating STEA observation frames from Prometheus and an explicit topology."""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from srs.prometheus_adapter import (
    build_stea_observation_frame,
    build_service_level_observation_frame,
    fetch_prometheus_range,
    load_directed_topology_csv,
    write_observation_frame,
)


def parse_timestamp(value: str) -> float:
    """Parse an ISO-8601 timestamp with an explicit timezone."""
    normalized = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid ISO-8601 timestamp: {value}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("timestamps must include a timezone, e.g. 2026-12-30T00:00:00Z")
    return parsed.astimezone(timezone.utc).timestamp()


def parse_query(value: str) -> tuple[str, str]:
    """Parse NAME=PROMQL while preserving equals signs in the PromQL expression."""
    name, separator, expression = value.partition("=")
    if not separator or not name.strip() or not expression.strip():
        raise argparse.ArgumentTypeError("queries must use NAME=PROMQL")
    return name.strip(), expression.strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch Prometheus range vectors and export a provenance-bearing STEA observation frame."
    )
    parser.add_argument("--prometheus-url", required=True, help="Prometheus base URL, without /api/v1")
    parser.add_argument("--topology-csv", required=True, type=Path, help="CSV with caller,callee columns")
    parser.add_argument("--start", required=True, type=parse_timestamp, help="ISO-8601 start timestamp with timezone")
    parser.add_argument("--end", required=True, type=parse_timestamp, help="ISO-8601 end timestamp with timezone")
    parser.add_argument("--cadence-seconds", required=True, type=int)
    parser.add_argument("--query", action="append", required=True, type=parse_query,
                        metavar="NAME=PROMQL", help="Named PromQL query; repeat for each telemetry feature")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON observation frame")
    parser.add_argument("--service-level", action="store_true", help="Preserve service identity and emit one row per service and time bucket")
    parser.add_argument("--service-label", default="service", help="Prometheus label containing the service name (default: service)")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--token-env", default="PROMETHEUS_BEARER_TOKEN",
                        help="Environment variable containing an optional bearer token")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    parsed_url = urlparse(args.prometheus_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        parser.error("--prometheus-url must be an absolute http(s) URL")
    if args.start >= args.end:
        parser.error("--start must be earlier than --end")
    if args.cadence_seconds <= 0 or args.timeout <= 0:
        parser.error("--cadence-seconds and --timeout must be positive")
    query_map = dict(args.query)
    if len(query_map) != len(args.query):
        parser.error("each --query metric name must be unique")
    if not args.topology_csv.is_file():
        parser.error(f"topology CSV does not exist: {args.topology_csv}")

    token = os.environ.get(args.token_env) or None
    try:
        metric_series = {
            name: fetch_prometheus_range(
                args.prometheus_url, expression, args.start, args.end, args.cadence_seconds,
                timeout=args.timeout, bearer_token=token,
            )
            for name, expression in query_map.items()
        }
        topology = load_directed_topology_csv(args.topology_csv)
        provenance = {
            "prometheus_url": args.prometheus_url.rstrip("/"),
            "query_map": query_map,
            "topology_source": str(args.topology_csv),
            "operator_family": "directed_load_aware",
            "expected_metrics": list(query_map),
            "authentication": "bearer_token" if token else "none",
        }
        frame_builder = build_service_level_observation_frame if args.service_level else build_stea_observation_frame
        frame_kwargs = {"service_label": args.service_label} if args.service_level else {}
        frame = frame_builder(
            metric_series, topology, start=args.start, end=args.end,
            cadence_seconds=args.cadence_seconds, provenance=provenance, **frame_kwargs,
        )
        write_observation_frame(frame, args.output)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"STEA ingestion failed: {exc}", file=sys.stderr)
        return 2

    print(f"Wrote {len(frame['records'])} observation records to {args.output}")
    print(f"Observation schema: {frame['schema_version']}")
    print("Outcome labels and prediction probabilities remain null pending independent validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
