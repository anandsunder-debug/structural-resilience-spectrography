"""Reproducible synthetic experiments for SRI/spectral feature ablations.

This module is a controlled research harness, not a production simulator or a
claim that the feature families predict real incidents. Each scenario is
generated from a deterministic seed. Models share the same seed-held-out split
and use a small NumPy ridge-regression baseline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import numpy as np

from .sri import compute_directed_sri
from .spectral import compute_spectral_features


@dataclass(frozen=True)
class ExperimentConfig:
    seeds: tuple[int, ...] = tuple(range(40))
    n_nodes: int = 8
    sampling_rate_hz: float = 16.0
    signal_window_size: int = 32
    train_fraction: float = 0.7
    ridge_alpha: float = 1.0
    load_levels: tuple[float, ...] = (0.45, 0.65, 0.8)
    graph_families: tuple[str, ...] = ("ring", "random")
    random_edge_probability: float = 0.25
    cascade_threshold: float = 0.92
    max_steps: int = 12

    def validate(self) -> None:
        if len(self.seeds) < 5 or self.n_nodes < 4:
            raise ValueError("at least 5 seeds and 4 nodes are required")
        if not 0.4 <= self.train_fraction <= 0.8:
            raise ValueError("train_fraction must be in [0.4, 0.8]")
        if self.ridge_alpha <= 0 or self.max_steps < 2:
            raise ValueError("ridge_alpha and max_steps must be positive")
        if not 0 < self.random_edge_probability <= 1:
            raise ValueError("random_edge_probability must be in (0, 1]")
        if any(not 0 < x < 1 for x in self.load_levels):
            raise ValueError("load levels must be in (0, 1)")
        if any(x not in {"ring", "random"} for x in self.graph_families):
            raise ValueError("unsupported graph family")


def _make_graph(rng: np.random.Generator, n: int, family: str, p: float) -> np.ndarray:
    a = np.zeros((n, n), dtype=float)
    if family == "ring":
        for i in range(n):
            a[i, (i + 1) % n] = 1.0
            a[i, (i + 2) % n] = 1.0
    else:
        mask = rng.random((n, n)) < p
        np.fill_diagonal(mask, False)
        a = mask.astype(float)
        # Ensure every node has at least one outgoing route.
        for i in range(n):
            if not np.any(a[i]):
                a[i, (i + 1) % n] = 1.0
    # Row-normalized routing fractions.
    return a / np.maximum(a.sum(axis=1, keepdims=True), 1.0)


def _simulate(seed: int, family: str, load: float, config: ExperimentConfig) -> dict[str, Any]:
    rng = np.random.default_rng(seed * 1009 + int(load * 1000) + (0 if family == "ring" else 7919))
    n = config.n_nodes
    adjacency = _make_graph(rng, n, family, config.random_edge_probability)
    capacity = np.full(n, 1.0)
    # Heterogeneity prevents every topology from having the same outcome.
    capacity *= rng.uniform(0.88, 1.12, size=n)
    current = np.full(n, load, dtype=float)
    failed = np.zeros(n, dtype=bool)
    initial = int(rng.integers(0, n))
    failed[initial] = True
    current[initial] = 0.0
    latency_trace = []
    error_trace = []

    for _ in range(config.max_steps):
        incoming = np.zeros(n)
        for i in np.flatnonzero(failed):
            # Failed nodes shed their nominal demand to reachable neighbours.
            targets = adjacency[i]
            incoming += targets * load * 1.25
        current = np.minimum(current + incoming, 2.0)
        overloaded = (current > capacity * config.cascade_threshold) & (~failed)
        # Overload causes the next failure wave; preserve a deterministic step.
        if np.any(overloaded):
            failed |= overloaded
            current[overloaded] = 0.0
        active = ~failed
        utilization = current[active] / capacity[active] if np.any(active) else np.array([2.0])
        mean_util = float(np.mean(utilization))
        error = float(np.mean(failed) + np.mean(np.maximum(current / capacity - 1.0, 0.0)))
        latency_trace.append(1.0 + 8.0 * mean_util + 20.0 * np.mean(failed))
        error_trace.append(error)
        if not np.any(overloaded):
            # Continue with low-amplitude telemetry so spectral features remain defined.
            latency_trace.extend([latency_trace[-1]] * (config.signal_window_size - len(latency_trace)))
            error_trace.extend([error_trace[-1]] * (config.signal_window_size - len(error_trace)))
            break

    latency = np.asarray(latency_trace[:config.signal_window_size], dtype=float)
    if latency.size < config.signal_window_size:
        latency = np.pad(latency, (0, config.signal_window_size-latency.size), mode="edge")
    # Add a small measurement ripple, independent of the outcome label.
    latency += rng.normal(0.0, 0.025, size=latency.size)
    spectral = compute_spectral_features(
        latency, config.sampling_rate_hz, window_size=config.signal_window_size
    )
    coupling = np.where(adjacency > 0, 0.08, 0.0)
    stress = np.clip(current / (2.0 * capacity), 0.0, 1.0)
    sri = compute_directed_sri(
        adjacency, coupling, stress, np.full(n, load * 0.1),
        np.full(n, load), condition_limit=1e12
    )
    # Binary outcome is defined by the simulated cascade, not inferred from features.
    cascade = bool(np.sum(failed) >= 2)
    return {
        "seed": seed, "family": family, "load": load,
        "cascade": int(cascade), "failed_nodes": int(np.sum(failed)),
        "sri_load": float(sri.sri_load),
        "spectral_rms": float(spectral["rms"]),
        "spectral_entropy": float(spectral["spectral_entropy"]),
        "spectral_centroid_hz": float(spectral["spectral_centroid_hz"]),
        "spectral_flatness": float(spectral["spectral_flatness"]),
        "mean_latency": float(np.mean(latency)),
        "metadata": {"initial_failed_node": initial, "operator": "synthetic_directed_routing"},
    }


def _auc(y: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y == 1]
    neg = scores[y == 0]
    if not pos.size or not neg.size:
        return float("nan")
    # Pairwise rank statistic; ties contribute one half.
    return float((np.sum(pos[:, None] > neg[None, :]) +
                  0.5 * np.sum(pos[:, None] == neg[None, :])) / (pos.size * neg.size))


def _metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    pred = (scores >= 0.5).astype(int)
    recalls = []
    for label in (0, 1):
        mask = y == label
        recalls.append(float(np.mean(pred[mask] == label)) if np.any(mask) else float("nan"))
    return {
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.nanmean(recalls)),
        "brier_score": float(np.mean((scores - y) ** 2)),
        "roc_auc": _auc(y, scores),
        "positive_rate": float(np.mean(y)),
    }


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray,
                 alpha: float) -> np.ndarray:
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-12] = 1.0
    train = (x_train - mean) / scale
    test = (x_test - mean) / scale
    # Unpenalized intercept.
    train = np.column_stack([np.ones(len(train)), train])
    test = np.column_stack([np.ones(len(test)), test])
    penalty = np.eye(train.shape[1]) * alpha
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(train.T @ train + penalty, train.T @ y_train)
    return np.clip(test @ weights, 0.0, 1.0)


def run_synthetic_experiment(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """Run matched SRI-only, spectral-only, and concatenated-feature comparisons."""
    cfg = config or ExperimentConfig()
    cfg.validate()
    rows = [
        _simulate(seed, family, load, cfg)
        for seed in cfg.seeds
        for family in cfg.graph_families
        for load in cfg.load_levels
    ]
    # Split by seed, not row, so variants of one seed cannot leak across partitions.
    ordered = np.asarray(sorted(cfg.seeds))
    rng = np.random.default_rng(20261230)
    shuffled = rng.permutation(ordered)
    cut = max(2, min(len(shuffled)-2, int(len(shuffled) * cfg.train_fraction)))
    train_seeds = set(int(x) for x in shuffled[:cut])
    train_mask = np.asarray([r["seed"] in train_seeds for r in rows])
    y = np.asarray([r["cascade"] for r in rows], dtype=float)
    feature_sets = {
        "sri_only": ["sri_load"],
        "spectral_only": ["spectral_rms", "spectral_entropy", "spectral_centroid_hz", "spectral_flatness"],
        "combined": ["sri_load", "spectral_rms", "spectral_entropy", "spectral_centroid_hz", "spectral_flatness"],
    }
    comparisons = {}
    for name, columns in feature_sets.items():
        x = np.asarray([[r[c] for c in columns] for r in rows], dtype=float)
        scores = _fit_predict(x[train_mask], y[train_mask], x[~train_mask], cfg.ridge_alpha)
        comparisons[name] = {
            "features": columns,
            "metrics": _metrics(y[~train_mask], scores),
        }
    # Stable serialization and content hash provide a reproducibility fingerprint.
    payload = {"config": asdict(cfg), "rows": rows}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {
        "experiment": "synthetic_structural_spectral_ablation_v1",
        "research_status": "synthetic_demonstration_not_real_world_validation",
        "config": asdict(cfg),
        "row_count": len(rows),
        "train_seed_count": len(train_seeds),
        "test_seed_count": len(cfg.seeds) - len(train_seeds),
        "train_seeds": sorted(train_seeds),
        "test_seeds": sorted(set(cfg.seeds) - train_seeds),
        "comparisons": comparisons,
        "rows": rows,
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "limitations": [
            "Synthetic routing and overload rules are illustrative, not calibrated to production systems.",
            "A single fixed seed split and ridge baseline do not establish generalization.",
            "No causal interpretation or production predictive claim is supported.",
            "Feature concatenation is an ablation, not a learned or canonical composite SRI score.",
        ],
    }
