import numpy as np
import pytest

from srs.phase45_capacity_recovery import (
    CapacityRecoveryConfig, _redistribute_load, run_capacity_aware_recovery_experiment,
)


def test_capacity_aware_routing_prefers_destination_with_more_headroom():
    adjacency = np.zeros((3, 3))
    adjacency[0, 1] = adjacency[0, 2] = 1.0
    current = np.array([0.4, 0.7, 0.2])
    capacity = np.ones(3)
    active = np.array([False, True, True])
    pending, unserved = _redistribute_load(
        adjacency, current, capacity, 0, active, 0.95, "capacity_aware"
    )
    assert pending[2] > pending[1]
    assert pending.sum() == pytest.approx(0.4)
    assert unserved == 0.0


def test_redistribution_reports_unserved_load_without_active_neighbours():
    adjacency = np.zeros((3, 3))
    adjacency[0, 1] = 1.0
    current = np.array([0.4, 0.2, 0.3])
    active = np.array([False, False, True])
    pending, unserved = _redistribute_load(
        adjacency, current, np.ones(3), 0, active, 0.95, "naive"
    )
    assert pending.sum() == 0.0
    assert unserved == pytest.approx(0.4)


def test_phase45_runs_matched_factorial_arms_and_restores_services():
    config = CapacityRecoveryConfig(
        seeds=tuple(range(8)), graph_families=("ring", "random"),
        load_levels=(0.45, 0.75), n_nodes=6, bootstrap_samples=200,
        repair_delay_steps=2,
    )
    result = run_capacity_aware_recovery_experiment(config)
    assert result["scenario_count"] == 32
    assert result["simulation_count"] == 128
    assert set(result["arm_means"]) == {
        "control_naive", "redundant_naive", "control_capacity_aware",
        "redundant_capacity_aware",
    }
    for row in result["scenarios"]:
        for arm in row["arms"].values():
            assert arm["recovery_observed"]
            assert arm["recovery_time_steps"] == arm["stabilization_steps"] + 2
            assert arm["failed_count_trace"][-1] == 0
            assert 0.0 <= arm["unavailable_service_fraction_time"] <= 1.0
    assert "topology_effect_under_capacity_aware_routing" in result["contrasts"]
    assert "mean_difference_in_differences" in result["difference_in_differences"]["cascade"]


def test_phase45_is_deterministic_and_reports_seed_cluster_uncertainty():
    config = CapacityRecoveryConfig(
        seeds=tuple(range(8)), graph_families=("ring",), load_levels=(0.6,),
        n_nodes=6, bootstrap_samples=200, experiment_seed=91,
    )
    first = run_capacity_aware_recovery_experiment(config)
    second = run_capacity_aware_recovery_experiment(config)
    assert first["sha256"] == second["sha256"]
    interval = first["contrasts"]["topology_effect_under_naive_routing"]["cascade"]
    assert interval["bootstrap_unit"] == "baseline_seed_cluster"
    assert interval["seed_cluster_count"] == 8


def test_phase45_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="at least 5"):
        run_capacity_aware_recovery_experiment(CapacityRecoveryConfig(seeds=(0, 1, 2, 3)))
