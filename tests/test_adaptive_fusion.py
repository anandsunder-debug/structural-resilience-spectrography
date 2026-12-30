import numpy as np

from srs.adaptive_fusion import run_adaptive_fusion_study
from srs.experiment import ExperimentConfig


def test_adaptive_fusion_uses_cross_fitted_predictions_and_context():
    config = ExperimentConfig(
        seeds=tuple(range(12)), n_nodes=6,
        graph_families=("ring", "random", "star", "mesh"),
        load_levels=(0.5, 0.7, 0.85), signal_window_size=32,
        train_fraction=0.67,
    )
    result = run_adaptive_fusion_study(
        config, noise_levels=(0.0, 0.1), missing_rates=(0.0, 0.2),
        folds=3, seed=29,
    )
    evaluated = [r for r in result["results"] if r["status"] == "evaluated"]
    assert result["evaluated_rows"] == 4 * 4 * 2 * 2
    assert {r["model"] for r in evaluated} == {
        "adaptive_cross_fitted", "fixed_combined", "sri_only", "spectral_only"
    }
    assert all(np.isfinite(r["metrics"]["accuracy"]) for r in evaluated)
    assert set(result["train_seeds"]).isdisjoint(result["test_seeds"])
    assert result["fusion_design"]["leakage_control"].startswith("meta-training")
