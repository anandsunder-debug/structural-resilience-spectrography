"""Leakage-aware adaptive fusion using cross-fitted branch predictions.

A ridge meta-learner receives out-of-fold SRI and spectral predictions plus
observable context (load, topology descriptors and telemetry-quality settings).
The held-out topology and test seeds are never used to fit either layer.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .experiment import ExperimentConfig, _fit_predict, _metrics, _simulate
from .generalization import FEATURES


def _corrupt(x: np.ndarray, train_reference: np.ndarray, noise: float,
             missing: float, rng: np.random.Generator) -> np.ndarray:
    out = x.copy()
    scale = train_reference.std(axis=0)
    scale[scale < 1e-12] = 1.0
    if noise:
        out += rng.normal(0.0, noise, size=out.shape) * scale
    if missing:
        mask = rng.random(out.shape) < missing
        out[mask] = np.broadcast_to(train_reference.mean(axis=0), out.shape)[mask]
    return out


def _context(rows: list[dict[str, Any]], noise: float, missing: float) -> np.ndarray:
    # Topology descriptors are measurable graph properties, not family labels.
    return np.asarray([
        [
            row["load"],
            row["topology_density"],
            row["topology_degree_cv"],
            row["topology_reciprocity"],
            noise,
            missing,
            row["load"] * noise,
            row["load"] * missing,
            row["topology_density"] * noise,
            row["topology_degree_cv"] * missing,
        ]
        for row in rows
    ], dtype=float)


def run_adaptive_fusion_study(
    config: ExperimentConfig | None = None,
    *,
    noise_levels: tuple[float, ...] = (0.0, 0.05, 0.15),
    missing_rates: tuple[float, ...] = (0.0, 0.1, 0.25),
    folds: int = 4,
    seed: int = 20261232,
) -> dict[str, Any]:
    """Evaluate cross-fitted contextual fusion on held-out topology and seeds."""
    cfg = config or ExperimentConfig(graph_families=("ring", "random", "star", "mesh"))
    cfg.validate()
    if len(cfg.graph_families) < 2 or folds < 2:
        raise ValueError("at least two topology families and two folds are required")
    if any(x < 0 or not np.isfinite(x) for x in noise_levels):
        raise ValueError("noise levels must be finite and nonnegative")
    if any(x < 0 or x >= 1 or not np.isfinite(x) for x in missing_rates):
        raise ValueError("missing rates must be finite and in [0, 1)")
    seeds = np.asarray(sorted(set(cfg.seeds)), dtype=int)
    if len(seeds) < folds + 3:
        raise ValueError("more distinct seeds are required for the requested folds")
    split_rng = np.random.default_rng(seed)
    shuffled = split_rng.permutation(seeds)
    cut = max(folds + 1, min(len(seeds) - 2, int(len(seeds) * cfg.train_fraction)))
    train_seeds = np.asarray(sorted(shuffled[:cut]), dtype=int)
    test_seeds = np.asarray(sorted(shuffled[cut:]), dtype=int)

    rows = [
        _simulate(int(s), family, load, cfg)
        for s in seeds for family in cfg.graph_families for load in cfg.load_levels
    ]
    y = np.asarray([r["cascade"] for r in rows], dtype=float)
    family_arr = np.asarray([r["family"] for r in rows])
    seed_arr = np.asarray([r["seed"] for r in rows])
    x_all = {
        name: np.asarray([[r[col] for col in cols] for r in rows], dtype=float)
        for name, cols in FEATURES.items()
    }
    context_clean = _context(rows, 0.0, 0.0)
    results: list[dict[str, Any]] = []

    for held_out in cfg.graph_families:
        train_mask = (family_arr != held_out) & np.isin(seed_arr, train_seeds)
        test_mask = (family_arr == held_out) & np.isin(seed_arr, test_seeds)
        if len(np.unique(y[train_mask])) < 2 or len(np.unique(y[test_mask])) < 2:
            results.append({"held_out_family": held_out, "status": "inconclusive_single_class"})
            continue
        train_indices = np.flatnonzero(train_mask)
        test_indices = np.flatnonzero(test_mask)
        fold_order = split_rng.permutation(train_seeds)
        seed_folds = np.array_split(fold_order, folds)

        for noise in noise_levels:
            for missing in missing_rates:
                cond_rng = np.random.default_rng(
                    seed + int(noise * 10000) * 31 + int(missing * 10000) * 101
                    + sum(ord(c) for c in held_out)
                )
                x_corrupted = {
                    name: _corrupt(x, x[train_mask], noise, missing, cond_rng)
                    for name, x in x_all.items()
                }
                oof = np.zeros((len(train_indices), 2), dtype=float)
                for fold_seeds in seed_folds:
                    valid_global = train_indices[np.isin(seed_arr[train_indices], fold_seeds)]
                    fit_global = train_indices[~np.isin(seed_arr[train_indices], fold_seeds)]
                    valid_local = np.searchsorted(train_indices, valid_global)
                    for branch_idx, branch in enumerate(("sri_only", "spectral_only")):
                        oof[valid_local, branch_idx] = _fit_predict(
                            x_corrupted[branch][fit_global], y[fit_global],
                            x_corrupted[branch][valid_global], cfg.ridge_alpha,
                        )

                test_branch_scores = np.column_stack([
                    _fit_predict(
                        x_corrupted[branch][train_indices], y[train_indices],
                        x_corrupted[branch][test_indices], cfg.ridge_alpha,
                    )
                    for branch in ("sri_only", "spectral_only")
                ])
                context = _context(rows, noise, missing)
                meta_train = np.column_stack([oof, context[train_indices]])
                meta_test = np.column_stack([test_branch_scores, context[test_indices]])
                adaptive_scores = _fit_predict(
                    meta_train, y[train_indices], meta_test, cfg.ridge_alpha
                )
                # Fixed concatenation is the matched non-adaptive comparator.
                fixed_scores = _fit_predict(
                    x_corrupted["combined"][train_indices], y[train_indices],
                    x_corrupted["combined"][test_indices], cfg.ridge_alpha,
                )
                for model, scores in (
                    ("adaptive_cross_fitted", adaptive_scores),
                    ("fixed_combined", fixed_scores),
                    ("sri_only", _fit_predict(
                        x_corrupted["sri_only"][train_indices], y[train_indices],
                        x_corrupted["sri_only"][test_indices], cfg.ridge_alpha)),
                    ("spectral_only", _fit_predict(
                        x_corrupted["spectral_only"][train_indices], y[train_indices],
                        x_corrupted["spectral_only"][test_indices], cfg.ridge_alpha)),
                ):
                    results.append({
                        "held_out_family": held_out,
                        "model": model,
                        "noise_std_train_feature_units": float(noise),
                        "missing_feature_rate": float(missing),
                        "train_rows": int(train_mask.sum()),
                        "test_rows": int(test_mask.sum()),
                        "train_seeds": train_seeds.tolist(),
                        "test_seeds": test_seeds.tolist(),
                        "metrics": _metrics(y[test_indices], scores),
                        "status": "evaluated",
                    })

    evaluated = [r for r in results if r["status"] == "evaluated"]
    return {
        "experiment": "synthetic_cross_fitted_contextual_adaptive_fusion_v1",
        "research_status": "synthetic_demonstration_not_real_world_validation",
        "config": {**cfg.__dict__, "graph_families": list(cfg.graph_families)},
        "train_seeds": train_seeds.tolist(),
        "test_seeds": test_seeds.tolist(),
        "folds": folds,
        "noise_levels": list(noise_levels),
        "missing_rates": list(missing_rates),
        "evaluated_rows": len(evaluated),
        "results": results,
        "fusion_design": {
            "method": "ridge stacking on cross-fitted branch predictions plus context",
            "context": ["load", "topology_density", "topology_degree_cv",
                        "topology_reciprocity", "noise_level", "missing_rate",
                        "load_noise_interaction", "load_missing_interaction",
                        "density_noise_interaction", "degree_cv_missing_interaction"],
            "leakage_control": "meta-training branch predictions are out-of-fold by seed",
            "fixed_comparator": "matched ridge model over concatenated SRI and spectral features",
        },
        "limitations": [
            "Synthetic labels and topology descriptors are generated by an illustrative simulator.",
            "Noise and missingness settings are known experimental conditions; deployment would require measured quality indicators.",
            "Cross-fitting reduces stacking leakage but does not create independent external validation.",
            "The contextual gate is a ridge meta-learner, not a causal mechanism or canonical resilience index.",
            "No production predictive, causal or operational claim is established.",
        ],
    }
