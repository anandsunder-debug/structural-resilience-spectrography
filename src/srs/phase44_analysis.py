"""Phase 4.4 topology/load-conditioned intervention analysis.

Estimates paired Group A minus Control outcome differences by topology and load,
then tests whether spectral perturbations add held-out-seed explanatory value
beyond topology and utilization. All inference is limited to the synthetic
simulator and the intervention encoded by the supplied Phase 4.3 records.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

OUTCOMES = (
    "failed_node_fraction",
    "unavailable_service_fraction_time",
    "cascade",
    "stabilization_steps",
)
SPECTRAL_FEATURES = (
    "delta_algebraic_connectivity_lambda2",
    "delta_directed_adjacency_spectral_radius",
    "delta_principal_eigenvector_ipr",
)


def _cluster_values(records: list[dict[str, Any]], outcome: str,
                    family: str | None = None, load: float | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
    selected = [
        r for r in records
        if (family is None or r["family"] == family)
        and (load is None or np.isclose(float(r["load"]), load))
    ]
    by_seed: dict[int, list[float]] = {}
    for row in selected:
        by_seed.setdefault(int(row["seed"]), []).append(
            float(row["outcome_delta"][outcome])
        )
    seeds = np.asarray(sorted(by_seed), dtype=int)
    values = np.asarray([np.mean(by_seed[int(seed)]) for seed in seeds], dtype=float)
    return seeds, values


def _bootstrap_mean(values: np.ndarray, samples: int,
                    rng: np.random.Generator) -> dict[str, Any]:
    if len(values) == 0:
        raise ValueError("cannot bootstrap an empty cluster sample")
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(np.mean(values)),
        "ci95": [float(np.quantile(draws, 0.025)),
                 float(np.quantile(draws, 0.975))],
        "seed_cluster_count": int(len(values)),
    }


def _design(records: list[dict[str, Any]], families: tuple[str, ...],
            train_stats: dict[str, tuple[float, float]] | None = None
            ) -> tuple[np.ndarray, dict[str, tuple[float, float]], list[str]]:
    loads = np.asarray([float(r["load"]) for r in records])
    load_mean = float(np.mean(loads)) if train_stats is None else train_stats["load"][0]
    load_std = float(np.std(loads)) if train_stats is None else train_stats["load"][1]
    load_std = load_std if load_std > 1e-12 else 1.0
    load_z = (loads - load_mean) / load_std
    columns = [np.ones(len(records)), load_z]
    names = ["intercept", "load_z"]
    for family in families[1:]:
        indicator = np.asarray([r["family"] == family for r in records], dtype=float)
        columns.extend([indicator, indicator * load_z])
        names.extend([f"family[{family}]", f"family[{family}]:load"])
    stats = {"load": (load_mean, load_std)}
    z_features: dict[str, np.ndarray] = {}
    for feature in SPECTRAL_FEATURES:
        raw = np.asarray([float(r["spectral_delta"][feature]) for r in records])
        if train_stats is None:
            mean, std = float(np.mean(raw)), float(np.std(raw))
        else:
            mean, std = train_stats[feature]
        std = std if std > 1e-12 else 1.0
        stats[feature] = (mean, std)
        z_features[feature] = (raw - mean) / std
    for feature in SPECTRAL_FEATURES:
        columns.extend([z_features[feature], z_features[feature] * load_z])
        names.extend([feature, f"{feature}:load"])
    return np.column_stack(columns), stats, names


def _fit_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ beta
    residual = y - pred
    sst = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "coefficients": beta,
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1.0 - np.sum(residual ** 2) / sst) if sst > 1e-12 else None,
    }


def _cv_comparison(records: list[dict[str, Any]], families: tuple[str, ...],
                   outcome: str, folds: int) -> dict[str, Any]:
    seeds = np.asarray(sorted({int(r["seed"]) for r in records}), dtype=int)
    if len(seeds) < folds:
        raise ValueError("number of independent seeds must be at least the fold count")
    fold_seeds = np.array_split(seeds, folds)
    baseline_actual, baseline_pred, spectral_pred = [], [], []
    for held_out in fold_seeds:
        held = set(int(s) for s in held_out)
        train = [r for r in records if int(r["seed"]) not in held]
        test = [r for r in records if int(r["seed"]) in held]
        x_train_full, stats, names = _design(train, families)
        x_test_full, _, _ = _design(test, families, stats)
        x_train_base = x_train_full[:, :2 + 2 * (len(families) - 1)]
        x_test_base = x_test_full[:, :2 + 2 * (len(families) - 1)]
        y_train = np.asarray([float(r["outcome_delta"][outcome]) for r in train])
        y_test = np.asarray([float(r["outcome_delta"][outcome]) for r in test])
        b0, *_ = np.linalg.lstsq(x_train_base, y_train, rcond=None)
        b1, *_ = np.linalg.lstsq(x_train_full, y_train, rcond=None)
        baseline_actual.extend(y_test.tolist())
        baseline_pred.extend((x_test_base @ b0).tolist())
        spectral_pred.extend((x_test_full @ b1).tolist())
    y = np.asarray(baseline_actual)
    p0, p1 = np.asarray(baseline_pred), np.asarray(spectral_pred)
    rmse0 = float(np.sqrt(np.mean((y - p0) ** 2)))
    rmse1 = float(np.sqrt(np.mean((y - p1) ** 2)))
    mae0 = float(np.mean(np.abs(y - p0)))
    mae1 = float(np.mean(np.abs(y - p1)))
    return {
        "grouped_seed_folds": int(folds),
        "held_out_seed_count": int(len(seeds)),
        "baseline_topology_load_model": {"rmse": rmse0, "mae": mae0},
        "spectral_augmented_model": {"rmse": rmse1, "mae": mae1},
        "rmse_improvement_baseline_minus_augmented": float(rmse0 - rmse1),
        "mae_improvement_baseline_minus_augmented": float(mae0 - mae1),
        "interpretation": (
            "Positive improvement means spectral deltas reduced held-out-seed error; "
            "negative means they worsened it. This is predictive comparison, not causality."
        ),
    }


def run_phase44_analysis(phase43_result: dict[str, Any], bootstrap_samples: int = 1000,
                         folds: int = 5, random_seed: int = 20261230
                         ) -> dict[str, Any]:
    """Run topology/load-conditioned paired effects and spectral interaction models."""
    if phase43_result.get("experiment") != "srui_phase_4_3_spectral_sensitivity_v1":
        raise ValueError("input must be a Phase 4.3 spectral sensitivity result")
    if bootstrap_samples < 100 or folds < 2:
        raise ValueError("bootstrap_samples must be >=100 and folds must be >=2")
    records = phase43_result.get("scenarios", [])
    if not records:
        raise ValueError("Phase 4.3 result contains no scenario records")
    families = tuple(dict.fromkeys(r["family"] for r in records))
    loads = tuple(sorted({float(r["load"]) for r in records}))
    seeds = sorted({int(r["seed"]) for r in records})
    if len(seeds) < folds:
        raise ValueError("independent seed count must be at least folds")
    rng = np.random.default_rng(random_seed)

    treatment_effects: dict[str, Any] = {}
    for outcome in OUTCOMES:
        _, overall = _cluster_values(records, outcome)
        cells = []
        for family in families:
            for load in loads:
                _, values = _cluster_values(records, outcome, family, load)
                summary = _bootstrap_mean(values, bootstrap_samples, rng)
                cells.append({
                    "family": family, "load": load,
                    "scenario_count": int(sum(
                        r["family"] == family and np.isclose(float(r["load"]), load)
                        for r in records
                    )),
                    **summary,
                })
        treatment_effects[outcome] = {
            "overall_seed_cluster_bootstrap": _bootstrap_mean(
                overall, bootstrap_samples, rng
            ),
            "family_load_effects": cells,
            "heterogeneity_range": {
                "minimum_cell_mean": float(min(c["mean"] for c in cells)),
                "maximum_cell_mean": float(max(c["mean"] for c in cells)),
                "range": float(max(c["mean"] for c in cells) -
                               min(c["mean"] for c in cells)),
            },
        }

    # Fit interpretable descriptive interaction models to paired outcome deltas.
    # Bootstrap resamples whole seed clusters, preserving all topology/load rows.
    interaction_models: dict[str, Any] = {}
    for outcome in ("failed_node_fraction", "unavailable_service_fraction_time"):
        x, stats, names = _design(records, families)
        y = np.asarray([float(r["outcome_delta"][outcome]) for r in records])
        fit = _fit_metrics(x, y)
        cluster_ids = np.asarray([int(r["seed"]) for r in records])
        unique_seeds = np.asarray(seeds, dtype=int)
        boot_beta = []
        for _ in range(bootstrap_samples):
            sampled = rng.choice(unique_seeds, size=len(unique_seeds), replace=True)
            idx = np.concatenate([np.flatnonzero(cluster_ids == s) for s in sampled])
            xb, _, _ = _design([records[i] for i in idx], families, stats)
            yb = y[idx]
            beta, *_ = np.linalg.lstsq(xb, yb, rcond=None)
            boot_beta.append(beta)
        boot = np.asarray(boot_beta)
        coefficient_rows = []
        for i, name in enumerate(names):
            coefficient_rows.append({
                "term": name,
                "estimate": float(fit["coefficients"][i]),
                "ci95": [float(np.quantile(boot[:, i], 0.025)),
                         float(np.quantile(boot[:, i], 0.975))],
            })
        interaction_models[outcome] = {
            "model": "OLS descriptive interaction model with family fixed effects, load, spectral deltas and spectral_delta×load terms",
            "r2_in_sample": fit["r2"],
            "rmse_in_sample": fit["rmse"],
            "coefficients_seed_cluster_bootstrap": coefficient_rows,
            "bootstrap_samples": int(bootstrap_samples),
            "seed_cluster_count": int(len(unique_seeds)),
            "feature_standardization": {
                key: {"mean": float(value[0]), "std": float(value[1])}
                for key, value in stats.items()
            },
        }

    predictive_comparison = {
        outcome: _cv_comparison(records, families, outcome, folds)
        for outcome in ("failed_node_fraction", "unavailable_service_fraction_time")
    }
    payload = {
        "input_phase43_sha256": phase43_result.get("sha256"),
        "treatment_effects": treatment_effects,
        "interaction_models": interaction_models,
        "predictive_comparison": predictive_comparison,
    }
    digest = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    return {
        "experiment": "srui_phase_4_4_conditioned_intervention_analysis_v1",
        "research_status": "synthetic_conditioned_intervention_analysis_not_production_validation",
        "input_phase43_sha256": phase43_result.get("sha256"),
        "scenario_count": len(records),
        "seed_count": len(seeds),
        "topology_families": list(families),
        "load_levels": list(loads),
        "bootstrap_samples": int(bootstrap_samples),
        "treatment_effects": treatment_effects,
        "interaction_models": interaction_models,
        "predictive_comparison": predictive_comparison,
        "limitations": [
            "All outcomes and predictors originate from the synthetic Phase 4.2/4.3 simulator.",
            "Paired differences estimate the encoded Group A intervention effect only under simulator assumptions.",
            "Regression coefficients and bootstrap intervals are descriptive conditional associations, not causal mediation.",
            "Grouped cross-validation holds out seed clusters but does not establish generalization to real services or unseen simulator mechanisms.",
            "Spectral descriptors are reconstructed from configured graphs; topology direction and routing semantics remain simplified.",
            "No production calibration, service recovery model, or independently labelled real-system outcome is included.",
        ],
        "sha256": digest,
    }
