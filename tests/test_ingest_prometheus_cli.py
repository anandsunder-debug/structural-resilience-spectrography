from __future__ import annotations

import json

from srs import prometheus_adapter
from scripts import ingest_prometheus


def test_cli_writes_observation_frame_with_explicit_topology_and_queries(tmp_path, monkeypatch, capsys):
    topology_path = tmp_path / "topology.csv"
    topology_path.write_text("caller,callee\napi,orders\norders,db\n", encoding="utf-8")
    output_path = tmp_path / "frame.json"
    calls = []

    def fake_fetch(base_url, query, start, end, step, **kwargs):
        calls.append((base_url, query, start, end, step, kwargs))
        return [prometheus_adapter.PrometheusSeries({}, ((start, 0.2),))]

    monkeypatch.setattr(ingest_prometheus, "fetch_prometheus_range", fake_fetch)
    monkeypatch.setenv("PROM_TOKEN_TEST", "secret-token")
    result = ingest_prometheus.main([
        "--prometheus-url", "https://prom.example",
        "--topology-csv", str(topology_path),
        "--start", "2026-12-30T00:00:00Z",
        "--end", "2026-12-30T00:02:00+00:00",
        "--cadence-seconds", "60",
        "--query", "latency_seconds=histogram_quantile(0.95, rate(http_latency_bucket[5m]))",
        "--query", "error_rate=sum(rate(http_errors_total[5m]))",
        "--output", str(output_path),
        "--token-env", "PROM_TOKEN_TEST",
    ])

    assert result == 0
    assert len(calls) == 2
    assert all(call[5]["bearer_token"] == "secret-token" for call in calls)
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["provenance"]["operator_family"] == "directed_load_aware"
    assert payload["provenance"]["query_map"]["latency_seconds"].startswith("histogram_quantile")
    assert payload["topology"]["direction"] == "caller_to_callee"
    assert payload["records"][0]["outcome_label"] is None
    assert payload["records"][0]["prediction_probabilities"] is None
    assert "Wrote 3 observation records" in capsys.readouterr().out


def test_cli_rejects_timezone_naive_timestamps():
    import pytest
    with pytest.raises(Exception):
        ingest_prometheus.parse_timestamp("2026-12-30T00:00:00")
