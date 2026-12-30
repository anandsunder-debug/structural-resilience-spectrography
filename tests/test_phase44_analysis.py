import numpy as np
import pytest

from srs.intervention_experiment import MatchedInterventionConfig, run_matched_control_group_a
from srs.phase44_analysis import run_phase44_analysis
from srs.spectral_sensitivity import run_spectral_sensitivity


def _phase43():
    phase42 = run_matched_control_group_a(MatchedInterventionConfig(
        seeds=tuple(range(12)),
        graph_families=("ring", "random"),
        load_levels=(0.45, 0.75),
        n_nodes=6,
        bootstrap_samples=100,
    ))
    return run_spectral_sensitivity(phase42)


def test_phase44_returns_conditioned_effects_and_predictive_comparison():
    result = run_phase44_analysis(_phase43(), bootstrap_samples=100, folds=3)
    assert result["experiment"] == "srui_phase_4_4_conditioned_intervention_analysis_v1"
    assert result["scenario_count"] == 48
    assert result["seed_count"] == 12
    cells = result["treatment_effects"]["failed_node_fraction"]["family_load_effects"]
    assert len(cells) == 4
    assert all(len(cell["ci95"]) == 2 for cell in cells)
    assert "rmse_improvement_baseline_minus_augmented" in result["predictive_comparison"]["failed_node_fraction"]
    assert result["input_phase43_sha256"]


def test_phase44_is_deterministic_for_fixed_inputs():
    phase43 = _phase43()
    first = run_phase44_analysis(phase43, bootstrap_samples=100, folds=3, random_seed=91)
    second = run_phase44_analysis(phase43, bootstrap_samples=100, folds=3, random_seed=91)
    assert first["sha256"] == second["sha256"]


def test_phase44_rejects_wrong_input_and_invalid_settings():
    with pytest.raises(ValueError, match="Phase 4.3"):
        run_phase44_analysis({"experiment": "other"})
    with pytest.raises(ValueError, match="bootstrap_samples"):
        run_phase44_analysis(_phase43(), bootstrap_samples=10, folds=3)
    with pytest.raises(ValueError, match="seed count"):
        run_phase44_analysis(_phase43(), bootstrap_samples=100, folds=20)


def test_phase44_coefficients_and_intervals_are_finite():
    result = run_phase44_analysis(_phase43(), bootstrap_samples=100, folds=3)
    for outcome in ("failed_node_fraction", "unavailable_service_fraction_time"):
        rows = result["interaction_models"][outcome]["coefficients_seed_cluster_bootstrap"]
        assert rows
        for row in rows:
            assert np.isfinite(row["estimate"])
            assert np.all(np.isfinite(row["ci95"]))
