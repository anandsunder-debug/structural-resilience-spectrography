"""Out-of-topology and telemetry-corruption generalization study.

Training and test seeds are disjoint. Each model trains on clean scenarios from
all but one graph family and is tested on the held-out family under clean and
corrupted telemetry. All evaluations remain synthetic.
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
    """Evaluate held-out topology families with disjoint seed groups.

    The model trains on clean features from non-held-out families and training
    seeds. Evaluation uses only held-out-family scenarios from disjoint test
    seeds. Noise is Gaussian in training-standardized feature units. Missing
    test values are mean-imputed using the clean training feature means.
    """
    cfg = config or ExperimentConfig(graph_families=("ring", "random", "star", "mesh"))
    cfg.validate()
    if len(cfg.graph_families) < 2:
        raise ValueError("at least two graph families are required")
    if not noise_levels or not missing_rates:
        raise ValueError("noise_levels and missing_rates must not be empty")
    if any(not np.isfinite(x) or x < 0 for x in noise_levels):
        raise ValueError("noise levels must be finite and nonnegative")
    if any(not np.isfinite(x) or not 0 <= x < 1 for x in missing_rates):
        raise ValueError("missing rates must be finite and in [0, 1)")
    unique_seeds = np.asarray(sorted(set(cfg.seeds)), dtype=int)
    if len(unique_seeds) < 5:
        raise ValueError("at least five distinct seeds are required")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_seeds)
    cut = max(2, min(len(shuffled) - 2, int(len(shuffled) * cfg.train_fraction)))
    train_seeds = set(int(x) for x in shuffled[:cut])
    test_seeds = set(int(x) for x in shuffled[cut:])

    rows = [
        _simulate(s, family, load, cfg)
        for s in sorted(unique_seeds)
        for family in cfg.graph_families
        for load in cfg.load_levels
    ]
    y = np.asarray([r["cascade"] for r in rows], dtype=float)
    families = np.asarray([r["family"] for r in rows])
    row_seeds = np.asarray([r["seed"] for r in rows])
    results = []
    for held_out in cfg.graph_families:
        train_mask = (families != held_out) & np.isin(row_seeds, list(train_seeds))
        test_mask = (families == held_out) & np.isin(row_seeds, list(test_seeds))
        if len(np.unique(y[train_mask])) < 2 or len(np.unique(y[test_mask])) < 2:
            results.append({
                "held_out_family": held_out,
                "status": "inconclusive_single_class",
                "train_rows": int(train_mask.sum()),
                "test_rows": int(test_mask.sum()),
                "train_seeds": sorted(train_seeds),
                "test_seeds": sorted(test_seeds),
            })
            continue
        for model, columns in FEATURES.items():
            x = np.asarray([[r[c] for c in columns] for r in rows], dtype=float)
            x_train, x_test = x[train_mask], x[test_mask]
            train_mean = x_train.mean(axis=0)
            train_scale = x_train.std(axis=0)
            train_scale[train_scale < 1e-12] = 1.0
            for noise in noise_levels:
                for missing in missing_rates:
                    corrupted = x_test.copy()
                    if noise:
                        corrupted += rng.normal(0.0, noise, size=corrupted.shape) * train_scale
                    if missing:
                        mask = rng.random(corrupted.shape) < missing
                        corrupted[mask] = np.broadcast_to(train_mean, corrupted.shape)[mask]
                    scores = _fit_predict(x_train, y[train_mask], corrupted, cfg.ridge_alpha)
                    results.append({
                        "held_out_family": held_out,
                        "model": model,
                        "noise_std_train_feature_units": float(noise),
                        "missing_feature_rate": float(missing),
                        "train_rows": int(train_mask.sum()),
                        "test_rows": int(test_mask.sum()),
                        "train_seeds": sorted(train_seeds),
                        "test_seeds": sorted(test_seeds),
                        "metrics": _metrics(y[test_mask], scores),
                        "status": "evaluated",
                    })
    return {
        "experiment": "synthetic_leave_one_topology_out_telemetry_robustness_v2",
        "research_status": "synthetic_demonstration_not_real_world_validation",
        "config": {**cfg.__dict__, "graph_families": list(cfg.graph_families)},
        "train_seeds": sorted(train_seeds),
        "test_seeds": sorted(test_seeds),
        "noise_levels": list(noise_levels),
        "missing_rates": list(missing_rates),
        "results": results,
        "limitations": [
            "Graph families and telemetry corruption are synthetic and illustrative.",
            "Training and test seeds are disjoint, but the finite topology family set is small.",
            "Noise and mean-imputed missingness do not represent all real telemetry faults.",
            "A held-out topology family may still share structural motifs with training families.",
            "No real-world generalization, causal inference or operational validation is established.",
        ],
    }
