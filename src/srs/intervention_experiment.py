"""Matched synthetic resilience experiments for Control vs Group A.

The experiment reuses each baseline graph, capacity vector, initial failed
service, and workload in both arms. Group A differs only by the configured
redundant-dependency edge additions. Results are synthetic and do not establish
production effects or causal claims beyond the explicitly controlled simulator.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import numpy as np

from .experiment import _make_graph
from .interventions import RedundantDependencyConfig, apply_redundant_dependency_intervention


@dataclass(frozen=True)
class MatchedInterventionConfig:
    seeds: tuple[int, ...] = tuple(range(100))
    graph_families: tuple[str, ...] = ("ring", "random", "star", "mesh")
    load_levels: tuple[float, ...] = (0.45, 0.65, 0.8)
    n_nodes: int = 8
    random_edge_probability: float = 0.25
    cascade_threshold: float = 0.95
    redundancy_additions: int = 1
    max_steps: int = 20
    bootstrap_samples: int = 2000
    experiment_seed: int = 20261230

    def validate(self) -> None:
        if len(self.seeds) < 5 or self.n_nodes < 4:
            raise ValueError("at least 5 seeds and 4 nodes are required")
        if not self.graph_families or any(f not in {"ring", "random", "star", "mesh"} for f in self.graph_families):
            raise ValueError("graph_families must use ring, random, star, or mesh")
        if not self.load_levels or any(not 0 < x < 1 for x in self.load_levels):
            raise ValueError("load_levels must be non-empty and in (0, 1)")
        if not 0 < self.random_edge_probability <= 1:
            raise ValueError("random_edge_probability must be in (0, 1]")
        if not 0.5 < self.cascade_threshold <= 1.5:
            raise ValueError("cascade_threshold must be in (0.5, 1.5]")
        if self.redundancy_additions < 1 or self.max_steps < 1:
            raise ValueError("redundancy_additions and max_steps must be positive")
        if self.bootstrap_samples < 100:
            raise ValueError("bootstrap_samples must be at least 100")


def _simulate_failure(adjacency: np.ndarray, capacity: np.ndarray, utilization: float,
                      initial_failed_node: int, threshold: float,
                      max_steps: int) -> dict[str, Any]:
    """Redistribute carried load from failed services over outgoing edges."""
    n = len(capacity)
    current = utilization * capacity.copy()
    failed = np.zeros(n, dtype=bool)
    failed[initial_failed_node] = True
    row = adjacency[initial_failed_node]
    total = float(np.sum(row))
    pending = current[initial_failed_node] * row / total if total > 0 else np.zeros(n)
    current[initial_failed_node] = 0.0
    failed_count_trace = [1]
    stabilization_steps = 0

    for step in range(1, max_steps + 1):
        current[~failed] += pending[~failed]
        pending = np.zeros(n, dtype=float)
        overloaded = (~failed) & (current > threshold * capacity)
        if not np.any(overloaded):
            stabilization_steps = step
            break
        for node in np.flatnonzero(overloaded):
            carried = float(current[node])
            failed[node] = True
            current[node] = 0.0
            targets = adjacency[node]
            edge_total = float(np.sum(targets))
            if edge_total > 0:
                pending += carried * targets / edge_total
        failed_count_trace.append(int(np.sum(failed)))
    else:
        stabilization_steps = max_steps

    return {
        "cascade": bool(np.sum(failed) >= 2),
        "failed_nodes": int(np.sum(failed)),
        "failed_node_fraction": float(np.mean(failed)),
        "unavailable_service_fraction_time": float(np.mean(failed_count_trace) / n),
        "stabilization_steps": stabilization_steps,
        "failed_count_trace": failed_count_trace,
    }


def _paired_bootstrap(rows: list[dict[str, Any]], metric: str, seeds: tuple[int, ...],
                      samples: int, rng: np.random.Generator) -> dict[str, Any]:
    """Bootstrap paired Group A minus Control differences by seed cluster."""
    by_seed: dict[int, list[float]] = {seed: [] for seed in seeds}
    for row in rows:
        by_seed[row["seed"]].append(float(row["group_a"][metric]) - float(row["control"][metric]))
    clusters = np.asarray([np.mean(by_seed[s]) for s in seeds if by_seed[s]], dtype=float)
    estimate = float(np.mean(clusters))
    boot = np.asarray([np.mean(rng.choice(clusters, size=len(clusters), replace=True))
                       for _ in range(samples)])
    return {
        "mean_group_a_minus_control": estimate,
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "bootstrap_unit": "baseline_seed_cluster",
        "seed_cluster_count": int(len(clusters)),
    }


def run_matched_control_group_a(config: MatchedInterventionConfig | None = None) -> dict[str, Any]:
    """Run paired baseline-control and redundant-dependency intervention arms."""
    cfg = config or MatchedInterventionConfig()
    cfg.validate()
    rng = np.random.default_rng(cfg.experiment_seed)
    rows: list[dict[str, Any]] = []

    for seed in cfg.seeds:
        for family_index, family in enumerate(cfg.graph_families):
            graph_seed = int(seed * 10007 + family_index * 7919 + cfg.experiment_seed)
            baseline = _make_graph(np.random.default_rng(graph_seed), cfg.n_nodes,
                                   family, cfg.random_edge_probability)
            capacity = np.random.default_rng(graph_seed + 1).uniform(0.88, 1.12, size=cfg.n_nodes)
            initial = int(np.random.default_rng(graph_seed + 2).integers(0, cfg.n_nodes))
            intervention = apply_redundant_dependency_intervention(
                baseline,
                RedundantDependencyConfig(additions=cfg.redundancy_additions, seed=graph_seed + 3),
            )
            for load in cfg.load_levels:
                control = _simulate_failure(baseline, capacity, load, initial,
                                            cfg.cascade_threshold, cfg.max_steps)
                group_a = _simulate_failure(intervention["adjacency"], capacity, load, initial,
                                            cfg.cascade_threshold, cfg.max_steps)
                rows.append({
                    "seed": int(seed), "family": family, "load": float(load),
                    "initial_failed_node": initial, "control": control, "group_a": group_a,
                    "edges_added": intervention["edges_added"],
                    "baseline_edge_count": int(np.count_nonzero(baseline)),
                    "group_a_edge_count": int(np.count_nonzero(intervention["adjacency"])),
                })

    metrics = ("cascade", "failed_node_fraction",
               "unavailable_service_fraction_time", "stabilization_steps")
    summaries = {}
    for metric in metrics:
        c = np.asarray([float(r["control"][metric]) for r in rows])
        a = np.asarray([float(r["group_a"][metric]) for r in rows])
        summaries[metric] = {
            "control_mean": float(np.mean(c)),
            "group_a_mean": float(np.mean(a)),
            "paired_difference": _paired_bootstrap(rows, metric, cfg.seeds,
                                                    cfg.bootstrap_samples, rng),
            "interpretation": (
                "Negative Group A minus Control favours Group A for cascade and failure burden. "
                "For stabilization_steps, negative means faster cessation of propagation, not recovery."
            ),
        }

    family_load = []
    for family in cfg.graph_families:
        for load in cfg.load_levels:
            subset = [r for r in rows if r["family"] == family and r["load"] == load]
            family_load.append({
                "family": family, "load": float(load), "scenario_count": len(subset),
                "control_cascade_rate": float(np.mean([r["control"]["cascade"] for r in subset])),
                "group_a_cascade_rate": float(np.mean([r["group_a"]["cascade"] for r in subset])),
                "control_failed_node_fraction": float(np.mean([r["control"]["failed_node_fraction"] for r in subset])),
                "group_a_failed_node_fraction": float(np.mean([r["group_a"]["failed_node_fraction"] for r in subset])),
            })

    payload = {"config": asdict(cfg), "rows": rows, "summaries": summaries}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    return {
        "experiment": "srui_phase_4_2_matched_control_group_a_v1",
        "research_status": "synthetic_simulator_experiment_not_production_validation",
        "config": asdict(cfg), "scenario_count": len(rows), "matched_pair_count": len(rows),
        "seed_count": len(cfg.seeds), "metrics": summaries, "family_load_results": family_load,
        "scenarios": rows, "sha256": digest,
        "limitations": [
            "Synthetic directed routing and capacity thresholds are illustrative and not production calibrated.",
            "Added dependencies are assumed eligible failover destinations; health, compatibility, latency and routing constraints are not modelled.",
            "Only one initial failure is injected per matched scenario; common-cause and concurrent failures are not modelled.",
            "Stabilization time is not recovery time. No repair or service restoration model is included.",
            "Bootstrap intervals resample baseline seed clusters and quantify synthetic experiment variability only.",
            "No real-world or general causal claim is established.",
        ],
    }
