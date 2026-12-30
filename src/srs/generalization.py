"""Out-of-topology and telemetry-corruption generalization study.

All evaluations remain synthetic. Models train on clean scenarios from all but
one graph family and are tested on the held-out family under clean and corrupted
telemetry. Corruption is applied only to held-out features.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .experiment import ExperimentConfig, _fit_predict, _metrics, _simulate


FEATURES = {
    "sri_only": ["sri_load"],
    "spectral_only": ["spectral_rms", "spectral_entropy", "spectral_centroid_hz", "spectral_flatness"],
    "combined": ["sri_load", "spectral_rms", "spectral_entropy", "spectral_centroid_hz", "spectral_flatness"],
    "load_only_control": ["load"],
}


def run_generalization_study(
    config: ExperimentConfig | None = None,
    *,
    noise_levels: tuple[float, ...] = (0.0, 0.05, 0.15),
    missing_rates: tuple[float, ...] = (0.0, 0.1, 0.25),
    seed: int = 20261231,
) -> dict[str, Any]:
    """Evaluate leave-one-graph-family-out generalization and telemetry corruption.

    Noise is Gaussian in training-standardized feature units. Missingness is
    simulated by replacing selected test feature values with the corresponding
    clean training mean (equivalent to mean imputation after standardization).
    """
    cfg = config or ExperimentConfig(graph_families=("ring", "random", "star", "mesh"))
    cfg.validate()
    if len(cfg.graph_families) < 2:
        raise ValueError("at least two graph families are required for held-out-family evaluation")
    if any(x < 0 for x in noise_levels) or any(not 0 <= x < 1 for x in missing_rates):
        raise ValueError("noise must be nonnegative and missing rates must be in [0, 1)")
    rows = [
        _simulate(s, family, load, cfg)
        for s in cfg.seeds for family in cfg.graph_families for load in cfg.load_levels
    ]
    y = np.asarray([r["cascade"] for r in rows], dtype=float)
    families = np.asarray([r["family"] for r in rows])
    rng = np.random.default_rng(seed)
    results = []
    for held_out in cfg.graph_families:
        train_mask = families != held_out
        test_mask = ~train_mask
        if len(np.unique(y[train_mask])) < 2 or len(np.unique(y[test_mask])) < 2:
            results.append({"held_out_family": held_out, "status": "inconclusive_single_class",
                            "train_rows": int(train_mask.sum()), "test_rows": int(test_mask.sum())})
            continue
        for model, columns in FEATURES.items():
            x = np.asarray([[r[c] for c in columns] for r in rows], dtype=float)
            x_train, x_test = x[train_mask], x[test_mask]
            mean = x_train.mean(axis=0)
            scale = x_train.std(axis=0)
            scale[scale < 1e-12] = 1.0
            for noise in noise_levels:
                for missing in missing_rates:
                    corrupted = x_test.copy()
                    if noise:
                        corrupted += rng.normal(0.0, noise, size=corrupted.shape) * scale
                    if missing:
                        mask = rng.random(corrupted.shape) < missing
                        corrupted[mask] = np.broadcast_to(mean, corrupted.shape)[mask]
                    scores = _fit_predict(x_train, y[train_mask], corrupted, cfg.ridge_alpha)
                    metrics = _metrics(y[test_mask], scores)
                    results.append({
                        "held_out_family": held_out, "model": model,
                        "noise_std_train_feature_units": float(noise),
                        "missing_feature_rate": float(missing),
                        "train_rows": int(train_mask.sum()), "test_rows": int(test_mask.sum()),
                        "metrics": metrics, "status": "evaluated",
                    })
    return {
        "experiment": "synthetic_leave_one_topology_out_telemetry_robustness_v1",
        "research_status": "synthetic_demonstration_not_real_world_validation",
        "config": {**cfg.__dict__, "graph_families": list(cfg.graph_families)},
        "noise_levels": list(noise_levels), "missing_rates": list(missing_rates),
        "results": results,
        "limitations": [
            "Graph families and telemetry corruption are synthetic and illustrative.",
            "Leave-one-family-out results depend on the small selected topology family set.",
            "Noise and mean-imputed missingness do not represent all real telemetry faults.",
            "No real-world generalization, causal inference or operational validation is established.",
        ],
    }
