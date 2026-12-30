import numpy as np

from srs.experiment import ExperimentConfig, run_robust_benchmark


def test_robust_benchmark_returns_repeated_metrics_and_controls():
    config = ExperimentConfig(
        seeds=tuple(range(12)),
        n_nodes=6,
        load_levels=(0.5, 0.7, 0.85),
        graph_families=("ring", "random"),
        signal_window_size=32,
        train_fraction=0.67,
    )
    result = run_robust_benchmark(
        config, repeats=3, permutations=2, bootstrap_samples=100, benchmark_seed=17
    )
    assert result["row_count"] == 12 * 3 * 2
    assert len(result["split_records"]) == 3
    assert set(result["metrics"]) == {
        "sri_only", "spectral_only", "combined", "load_only_control"
    }
    for model in result["metrics"].values():
        for metric in model.values():
            if metric["mean"] is not None:
                assert np.isfinite(metric["mean"])
                assert metric["ci95"][0] <= metric["ci95"][1]
    assert result["permutation_control"]["valid_permuted_auc_count"] > 0
    assert len(result["sha256"]) == 64
