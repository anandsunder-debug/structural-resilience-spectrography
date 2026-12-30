import numpy as np

from srs.intervention_experiment import MatchedInterventionConfig, run_matched_control_group_a


def test_matched_control_and_group_a_share_scenario_conditions():
    config = MatchedInterventionConfig(
        seeds=tuple(range(8)), graph_families=("ring", "random"),
        load_levels=(0.55, 0.75), n_nodes=6, bootstrap_samples=200,
    )
    result = run_matched_control_group_a(config)
    assert result["scenario_count"] == 8 * 2 * 2
    assert result["matched_pair_count"] == result["scenario_count"]
    for row in result["scenarios"]:
        assert row["control"]["failed_count_trace"][0] == 1
        assert row["group_a"]["failed_count_trace"][0] == 1
        assert row["control"]["failed_nodes"] >= 1
        assert row["group_a"]["failed_nodes"] >= 1
        assert row["group_a_edge_count"] == row["baseline_edge_count"] + 1
        assert row["control"]["failed_count_trace"][0] == row["group_a"]["failed_count_trace"][0]
    assert set(result["metrics"]) == {
        "cascade", "failed_node_fraction", "unavailable_service_fraction_time", "stabilization_steps"
    }


def test_matched_experiment_is_reproducible():
    config = MatchedInterventionConfig(
        seeds=tuple(range(8)), graph_families=("ring",), load_levels=(0.6,),
        n_nodes=6, bootstrap_samples=200, experiment_seed=71,
    )
    assert run_matched_control_group_a(config)["sha256"] == run_matched_control_group_a(config)["sha256"]


def test_paired_intervals_are_seed_clustered():
    result = run_matched_control_group_a(MatchedInterventionConfig(
        seeds=tuple(range(8)), graph_families=("ring",), load_levels=(0.6,),
        n_nodes=6, bootstrap_samples=200,
    ))
    for metric in result["metrics"].values():
        interval = metric["paired_difference"]
        assert interval["bootstrap_unit"] == "baseline_seed_cluster"
        assert interval["seed_cluster_count"] == 8
        assert np.isfinite(interval["mean_group_a_minus_control"])
