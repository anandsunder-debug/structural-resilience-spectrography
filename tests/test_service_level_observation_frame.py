import pytest

from srs.prometheus_adapter import (
    PrometheusSeries,
    build_service_level_observation_frame,
    service_topology_descriptors,
)


def topology():
    return {
        "nodes": ["api", "orders", "db"],
        "edges": [("api", "orders"), ("orders", "db")],
        "direction": "caller_to_callee",
    }


def provenance():
    return {
        "prometheus_url": "https://prometheus.example",
        "query_map": {"request_rate": "sum(rate(requests_total[5m])) by (service)"},
        "topology_source": "topology.csv",
        "operator_family": "directed_load_aware",
        "expected_metrics": ["request_rate", "p95_latency"],
    }


def test_service_local_topology_descriptors_are_directional():
    features = service_topology_descriptors(topology())
    assert features["api"]["service_out_degree"] == 1
    assert features["api"]["service_in_degree"] == 0
    assert features["orders"]["service_in_degree"] == 1
    assert features["orders"]["service_out_degree"] == 1
    assert features["db"]["service_in_degree"] == 1
    assert features["db"]["service_out_degree"] == 0


def test_frame_preserves_service_identity_and_missingness():
    series = {
        "request_rate": [
            PrometheusSeries({"service": "api", "instance": "a1"}, ((10, 10.0), (20, 12.0))),
            PrometheusSeries({"service": "api", "instance": "a2"}, ((10, 20.0),)),
            PrometheusSeries({"service": "orders"}, ((10, 5.0),)),
        ],
        "p95_latency": [PrometheusSeries({"service": "api"}, ((10, .2),))],
    }
    frame = build_service_level_observation_frame(
        series, topology(), start=10, end=20, cadence_seconds=10,
        provenance=provenance(),
    )
    assert frame["schema_version"] == "stea-observation-frame.v0.2"
    assert len(frame["records"]) == 6
    api_t10 = next(r for r in frame["records"] if r["service_id"] == "api" and r["timestamp"].endswith("10Z"))
    assert api_t10["telemetry_features"]["request_rate"] == pytest.approx(15.0)
    assert api_t10["telemetry_features"]["p95_latency"] == pytest.approx(.2)
    db_t20 = next(r for r in frame["records"] if r["service_id"] == "db" and r["timestamp"].endswith("20Z"))
    assert db_t20["telemetry_features"]["request_rate"] is None
    assert db_t20["quality"]["missingness_rate"] == 1.0
    assert db_t20["outcome_label"] is None


def test_service_frame_rejects_missing_or_unknown_service_label():
    with pytest.raises(ValueError, match="missing label"):
        build_service_level_observation_frame(
            {"request_rate": [PrometheusSeries({}, ((10, 1.0),))]},
            topology(), start=10, end=20, cadence_seconds=10, provenance=provenance(),
        )
    with pytest.raises(ValueError, match="absent from the explicit topology"):
        build_service_level_observation_frame(
            {"request_rate": [PrometheusSeries({"service": "ghost"}, ((10, 1.0),))]},
            topology(), start=10, end=20, cadence_seconds=10, provenance=provenance(),
        )


def test_service_frame_rejects_empty_label_name():
    with pytest.raises(ValueError, match="service_label"):
        build_service_level_observation_frame(
            {}, topology(), start=10, end=20, cadence_seconds=10,
            provenance=provenance(), service_label="",
        )
