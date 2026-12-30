import numpy as np

from srs.experiment import ExperimentConfig, run_synthetic_experiment


def test_synthetic_experiment_is_reproducible_and_split_by_seed():
    config = ExperimentConfig(
        seeds=tuple(range(12)),
        n_nodes=6,
        load_levels=(0.5, 0.7, 0.85),
        graph_families=("ring", "random"),
        signal_window_size=32,
        train_fraction=0.67,
    )
    first = run_synthetic_experiment(config)
    second = run_synthetic_experiment(config)
    assert first["sha256"] == second["sha256"]
    assert first["row_count"] == 12 * 3 * 2
    assert set(first["train_seeds"]).isdisjoint(first["test_seeds"])
    assert set(first["train_seeds"]) | set(first["test_seeds"]) == set(config.seeds)
    assert set(first["comparisons"]) == {"sri_only", "spectral_only", "combined"}
    assert all(np.isfinite(v["metrics"]["brier_score"])
               for v in first["comparisons"].values())


def test_experiment_rejects_invalid_configuration():
    config = ExperimentConfig(seeds=(1, 2), n_nodes=3)
    try:
        run_synthetic_experiment(config)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid config should be rejected")
