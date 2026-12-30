import numpy as np

from srs.experiment import ExperimentConfig
from srs.generalization import run_generalization_study


def test_generalization_study_holds_out_each_topology_and_corrupts_test_telemetry():
    config = ExperimentConfig(
        seeds=tuple(range(12)), n_nodes=6,
        graph_families=("ring", "random", "star", "mesh"),
        load_levels=(0.5, 0.7, 0.85), signal_window_size=32,
    )
    result = run_generalization_study(
        config, noise_levels=(0.0, 0.1), missing_rates=(0.0, 0.2), seed=9
    )
    evaluated = [r for r in result["results"] if r["status"] == "evaluated"]
    assert {r["held_out_family"] for r in evaluated} == set(config.graph_families)
    assert {r["model"] for r in evaluated} == {
        "sri_only", "spectral_only", "combined", "load_only_control"
    }
    assert len(evaluated) == 4 * 4 * 2 * 2
    assert all(np.isfinite(r["metrics"]["accuracy"]) for r in evaluated)
