import json
import pytest
from srs.prometheus_adapter import PrometheusSeries, align_prometheus_series, build_stea_observation_frame, load_directed_topology_csv, topology_descriptors, write_observation_frame

def test_alignment_preserves_missingness_and_averages_series():
    series = {"latency": [PrometheusSeries({"service":"a"}, ((10,.1),(20,.3))),
                          PrometheusSeries({"service":"b"}, ((10,.3),))],
              "errors": [PrometheusSeries({}, ((10,0.0),))]}
    rows = align_prometheus_series(series, start=10, end=20, cadence_seconds=10)
    assert rows[0]["metrics"]["latency"] == pytest.approx(.2)
    assert rows[1]["metrics"]["errors"] is None
    assert rows[1]["missingness_rate"] == .5

def test_topology_is_explicit_and_directional(tmp_path):
    path=tmp_path/"edges.csv"; path.write_text("caller,callee\napi,orders\norders,db\n")
    topology=load_directed_topology_csv(path)
    assert topology["direction"] == "caller_to_callee"
    assert topology_descriptors(topology)["topology_density"] == pytest.approx(1/3)

def test_observer_frame_does_not_invent_labels_or_probabilities(tmp_path):
    topology={"nodes":["api","db"],"edges":[("api","db")],"direction":"caller_to_callee"}
    series={"latency_seconds":[PrometheusSeries({},((10,.2),))]}
    provenance={"prometheus_url":"https://prometheus.example","query_map":{"latency_seconds":"query"},
                "topology_source":"edges.csv","operator_family":"directed_load_aware"}
    payload=build_stea_observation_frame(series,topology,start=10,end=20,cadence_seconds=10,provenance=provenance)
    assert payload["records"][0]["outcome_label"] is None
    out=tmp_path/"frame.json"; write_observation_frame(payload,out)
    assert json.loads(out.read_text())["schema_version"] == "stea-observation-frame.v0.1"

def test_rejects_bad_topology_and_unsupported_operator(tmp_path):
    path=tmp_path/"bad.csv"; path.write_text("caller,callee\napi,\n")
    with pytest.raises(ValueError): load_directed_topology_csv(path)
    with pytest.raises(ValueError,match="directed_load_aware"):
        build_stea_observation_frame({},{"nodes":["a","b"],"edges":[("a","b")],"direction":"caller_to_callee"},
          start=1,end=2,cadence_seconds=1,provenance={"prometheus_url":"x","query_map":{},
          "topology_source":"x","operator_family":"undirected_laplacian"})
