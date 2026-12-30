"""Paired, uncertainty-aware attribution of structural and telemetry evidence.

The evaluator compares architecture-only, telemetry-only and combined
probability predictions on identical observations. Confidence intervals use
cluster bootstrap resampling so repeated observations from one seed/group are
kept together. This module measures predictive information, not causality.
"""
from __future__ import annotations

from typing import Any
import numpy as np


def _validate_inputs(y, architecture, telemetry, combined, groups):
    n = len(y)
    if n < 10:
        raise ValueError("at least 10 matched observations are required")
    if any(x.ndim != 1 or len(x) != n for x in (architecture, telemetry, combined, groups)):
        raise ValueError("labels, predictions and groups must be aligned 1-D arrays")
    if not np.all(np.isfinite(y)) or not set(np.unique(y)).issubset({0.0, 1.0}):
        raise ValueError("labels must be finite binary values")
    if len(np.unique(y)) < 2:
        raise ValueError("both outcome classes must be present")
    for name, values in (("architecture", architecture), ("telemetry", telemetry), ("combined", combined)):
        if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
            raise ValueError(f"{name} predictions must be finite probabilities in [0, 1]")
    if len(np.unique(groups)) < 5:
        raise ValueError("at least five independent bootstrap groups are required")


def _brier(y, p):
    return float(np.mean((p - y) ** 2))


def _log_loss(y, p):
    clipped = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)))


def _auc(y, scores):
    positive, negative = scores[y == 1], scores[y == 0]
    if not positive.size or not negative.size:
        return float("nan")
    wins = np.sum(positive[:, None] > negative[None, :])
    ties = np.sum(positive[:, None] == negative[None, :])
    return float((wins + 0.5 * ties) / (positive.size * negative.size))


def _deltas(y, architecture, telemetry, combined):
    b_arch, b_tel, b_combined = _brier(y, architecture), _brier(y, telemetry), _brier(y, combined)
    return {
        "architecture_increment_over_telemetry": b_tel - b_combined,
        "telemetry_increment_over_architecture": b_arch - b_combined,
        "architecture_standalone_advantage": b_tel - b_arch,
        "combined_brier_change_vs_best_single": b_combined - min(b_arch, b_tel),
    }


def evaluate_evidence_attribution(
    labels: Any,
    architecture_probabilities: Any,
    telemetry_probabilities: Any,
    combined_probabilities: Any,
    *,
    groups: Any | None = None,
    bootstrap_samples: int = 2000,
    confidence: float = 0.95,
    minimum_effect: float = 0.005,
    seed: int = 20261233,
) -> dict[str, Any]:
    """Compare matched probability predictions using a grouped percentile bootstrap.

    groups should identify independent units such as scenario seeds, services,
    hosts or incident windows. All rows in a sampled group remain together.
    """
    y = np.asarray(labels, dtype=float)
    architecture = np.asarray(architecture_probabilities, dtype=float)
    telemetry = np.asarray(telemetry_probabilities, dtype=float)
    combined = np.asarray(combined_probabilities, dtype=float)
    group_values = np.arange(len(y)) if groups is None else np.asarray(groups)
    _validate_inputs(y, architecture, telemetry, combined, group_values)
    if bootstrap_samples < 200:
        raise ValueError("bootstrap_samples must be at least 200")
    if not 0.8 <= confidence < 1.0:
        raise ValueError("confidence must be in [0.8, 1)")
    if minimum_effect < 0 or not np.isfinite(minimum_effect):
        raise ValueError("minimum_effect must be finite and nonnegative")

    point = _deltas(y, architecture, telemetry, combined)
    unique_groups = np.unique(group_values)
    grouped_indices = {g: np.flatnonzero(group_values == g) for g in unique_groups}
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in point}
    for _ in range(bootstrap_samples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([grouped_indices[g] for g in sampled_groups])
        sample_y = y[indices]
        if len(np.unique(sample_y)) < 2:
            continue
        sample = _deltas(sample_y, architecture[indices], telemetry[indices], combined[indices])
        for name, value in sample.items():
            draws[name].append(value)

    if len(draws["architecture_increment_over_telemetry"]) < int(bootstrap_samples * 0.8):
        raise ValueError("too many single-class bootstrap samples; increase independent groups")

    tail = (1.0 - confidence) / 2.0
    intervals = {
        name: {
            "low": float(np.quantile(values, tail)),
            "high": float(np.quantile(values, 1.0 - tail)),
            "valid_replicates": len(values),
        }
        for name, values in draws.items()
    }
    arch_add = intervals["architecture_increment_over_telemetry"]["low"] > minimum_effect
    tel_add = intervals["telemetry_increment_over_architecture"]["low"] > minimum_effect
    arch_standalone = intervals["architecture_standalone_advantage"]["low"] > minimum_effect
    tel_standalone = intervals["architecture_standalone_advantage"]["high"] < -minimum_effect
    combined_degrades = (
        intervals["architecture_increment_over_telemetry"]["high"] < -minimum_effect
        and intervals["telemetry_increment_over_architecture"]["high"] < -minimum_effect
    )

    if arch_add and tel_add:
        state, explanation = "complementary_evidence", "Each source adds measurable predictive value beyond the other."
    elif arch_add:
        state, explanation = "structural_contribution", "Architecture adds predictive value beyond telemetry in this evaluation."
    elif tel_add:
        state, explanation = "telemetry_contribution", "Telemetry adds predictive value beyond architecture in this evaluation."
    elif combined_degrades:
        state, explanation = "combined_model_degrades", "The combined model is worse than both single-source models on Brier score."
    elif arch_standalone:
        state, explanation = "structural_dominant", "Architecture-only predictions outperform telemetry-only predictions; incremental fusion benefit was not established."
    elif tel_standalone:
        state, explanation = "telemetry_dominant", "Telemetry-only predictions outperform architecture-only predictions; incremental fusion benefit was not established."
    else:
        state, explanation = "insufficient_evidence", "Paired intervals do not establish source dominance or incremental contribution."

    return {
        "schema_version": "stea-evidence-attribution.v0.1",
        "method": "matched_brier_differences_with_grouped_percentile_bootstrap",
        "evidence_state": state,
        "explanation": explanation,
        "sample_count": int(len(y)),
        "independent_group_count": int(len(unique_groups)),
        "bootstrap_samples_requested": int(bootstrap_samples),
        "confidence_level": float(confidence),
        "minimum_effect": float(minimum_effect),
        "metrics": {
            "architecture_only": {"brier_score": _brier(y, architecture), "log_loss": _log_loss(y, architecture), "roc_auc": _auc(y, architecture)},
            "telemetry_only": {"brier_score": _brier(y, telemetry), "log_loss": _log_loss(y, telemetry), "roc_auc": _auc(y, telemetry)},
            "combined": {"brier_score": _brier(y, combined), "log_loss": _log_loss(y, combined), "roc_auc": _auc(y, combined)},
        },
        "paired_deltas": point,
        "confidence_intervals": intervals,
        "interpretation": {
            "positive_architecture_increment": "combined Brier is lower than telemetry-only Brier",
            "positive_telemetry_increment": "combined Brier is lower than architecture-only Brier",
            "positive_standalone_advantage": "architecture-only Brier is lower than telemetry-only Brier",
            "bootstrap_unit": "groups, not individual rows",
        },
        "limitations": [
            "Predictive attribution is not causal attribution.",
            "The result is conditional on the supplied cohort, observer frame, features, labels and prediction models.",
            "Bootstrap intervals quantify grouped resampling uncertainty, not external-domain generalization.",
            "The evaluator does not infer source quality when inputs are missing or misaligned; upstream contracts must report those conditions.",
        ],
    }


def run_synthetic_evidence_attribution(config=None, *, bootstrap_samples=1000, seed=20261233):
    """Run a deterministic synthetic demonstration with disjoint seed groups."""
    from .experiment import ExperimentConfig, _fit_predict, _simulate

    cfg = config or ExperimentConfig(graph_families=("ring", "random", "star", "mesh"))
    cfg.validate()
    if len(cfg.graph_families) < 2:
        raise ValueError("at least two topology families are required")
    seeds = np.asarray(sorted(set(cfg.seeds)), dtype=int)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(seeds)
    cut = max(2, min(len(shuffled) - 2, int(len(shuffled) * cfg.train_fraction)))
    train_seeds, test_seeds = set(int(x) for x in shuffled[:cut]), set(int(x) for x in shuffled[cut:])
    rows = [_simulate(int(s), family, load, cfg)
            for s in seeds for family in cfg.graph_families for load in cfg.load_levels]
    y = np.asarray([r["cascade"] for r in rows], dtype=float)
    row_seeds = np.asarray([r["seed"] for r in rows])
    train, test = np.isin(row_seeds, list(train_seeds)), np.isin(row_seeds, list(test_seeds))
    feature_sets = {
        "architecture": ["sri_load", "topology_density", "topology_degree_cv", "topology_reciprocity"],
        "telemetry": ["spectral_rms", "spectral_entropy", "spectral_centroid_hz", "spectral_flatness", "mean_latency"],
        "combined": ["sri_load", "topology_density", "topology_degree_cv", "topology_reciprocity",
                     "spectral_rms", "spectral_entropy", "spectral_centroid_hz", "spectral_flatness", "mean_latency"],
    }
    predictions = {}
    for source, columns in feature_sets.items():
        x = np.asarray([[row[c] for c in columns] for row in rows], dtype=float)
        predictions[source] = _fit_predict(x[train], y[train], x[test], cfg.ridge_alpha)
    result = evaluate_evidence_attribution(
        y[test], predictions["architecture"], predictions["telemetry"], predictions["combined"],
        groups=row_seeds[test], bootstrap_samples=bootstrap_samples, seed=seed,
    )
    result["experiment"] = "synthetic_stea_evidence_attribution_v1"
    result["research_status"] = "synthetic_demonstration_not_real_world_validation"
    result["split"] = {
        "train_seeds": sorted(train_seeds), "test_seeds": sorted(test_seeds),
        "topology_families": list(cfg.graph_families),
        "train_rows": int(train.sum()), "test_rows": int(test.sum()),
    }
    result["observer_frame"] = {
        "structural_source": "directed_load_aware_sri_plus_topology_descriptors",
        "telemetry_source": "latency_spectral_features_and_mean_latency",
        "label": "synthetic cascade outcome",
        "sampling_rate_hz": cfg.sampling_rate_hz,
        "signal_window_size": cfg.signal_window_size,
        "missingness": "none in this baseline run; explicit corruption studies remain separate",
        "provenance": "deterministic synthetic simulator; seed-held-out evaluation",
    }
    return result
