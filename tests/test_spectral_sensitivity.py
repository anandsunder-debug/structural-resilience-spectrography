import numpy as np
import pytest
from srs.intervention_experiment import MatchedInterventionConfig, run_matched_control_group_a
from srs.spectral_sensitivity import _laplacian_metrics, run_spectral_sensitivity

def test_laplacian_metrics_for_ring_are_finite_and_connected():
    a=np.zeros((4,4))
    for i in range(4): a[i,(i+1)%4]=1.0
    m=_laplacian_metrics(a)
    assert m["algebraic_connectivity_lambda2"]==pytest.approx(2.0)
    assert m["connected_component_count"]==1
    assert m["directed_edge_count"]==4
    assert all(np.isfinite(v) for v in m.values())

def test_disconnected_graph_has_zero_algebraic_connectivity():
    a=np.zeros((4,4)); a[0,1]=1.0
    m=_laplacian_metrics(a)
    assert m["algebraic_connectivity_lambda2"]==pytest.approx(0.0)
    assert m["connected_component_count"]==3

def test_phase43_reconstruction_and_reproducibility():
    phase42=run_matched_control_group_a(MatchedInterventionConfig(
      seeds=tuple(range(8)),graph_families=("ring","random"),load_levels=(0.55,0.75),n_nodes=6,bootstrap_samples=200))
    first=run_spectral_sensitivity(phase42); second=run_spectral_sensitivity(phase42)
    assert first["scenario_count"]==phase42["scenario_count"]
    assert first["input_phase42_sha256"]==phase42["sha256"]
    assert first["sha256"]==second["sha256"]
    assert len(first["family_load_results"])==4
    for row in first["scenarios"]:
      assert row["spectral_before"]["directed_edge_count"]<row["spectral_after"]["directed_edge_count"]
      assert np.isfinite(row["outcome_delta"]["failed_node_fraction"])

def test_phase43_rejects_unrelated_input():
    with pytest.raises(ValueError,match="Phase 4.2"):
      run_spectral_sensitivity({"experiment":"other"})
