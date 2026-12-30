"""Phase 4.5: capacity-aware routing and explicit service restoration."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import numpy as np

from .experiment import _make_graph
from .interventions import RedundantDependencyConfig, apply_redundant_dependency_intervention
from .mig_execution import build_phase45_seed_job, validate_phase45_seed_job

ARMS = ("control_naive", "redundant_naive", "control_capacity_aware", "redundant_capacity_aware")
METRICS = ("cascade", "peak_failed_node_fraction", "unavailable_service_fraction_time",
           "stabilization_steps", "recovery_time_steps", "unserved_load_fraction")


@dataclass(frozen=True)
class CapacityRecoveryConfig:
    seeds: tuple[int, ...] = tuple(range(100))
    graph_families: tuple[str, ...] = ("ring", "random", "star", "mesh")
    load_levels: tuple[float, ...] = (0.45, 0.65, 0.8)
    n_nodes: int = 8
    random_edge_probability: float = 0.25
    cascade_threshold: float = 0.95
    redundancy_additions: int = 1
    repair_delay_steps: int = 3
    max_propagation_steps: int = 20
    bootstrap_samples: int = 1000
    experiment_seed: int = 20261230
    workers: int = 1

    def validate(self) -> None:
        if len(self.seeds) < 5 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("at least 5 unique seeds are required")
        if self.n_nodes < 4:
            raise ValueError("n_nodes must be at least 4")
        if not self.graph_families or any(f not in {"ring", "random", "star", "mesh"} for f in self.graph_families):
            raise ValueError("unsupported graph family")
        if not self.load_levels or any(not 0 < x < 1 for x in self.load_levels):
            raise ValueError("load_levels must be non-empty and in (0, 1)")
        if not 0 < self.random_edge_probability <= 1:
            raise ValueError("random_edge_probability must be in (0, 1]")
        if not 0.5 < self.cascade_threshold <= 1.5:
            raise ValueError("cascade_threshold must be in (0.5, 1.5]")
        if self.redundancy_additions < 1 or self.repair_delay_steps < 1 or self.max_propagation_steps < 1:
            raise ValueError("redundancy, repair delay and propagation limit must be positive")
        if self.bootstrap_samples < 100:
            raise ValueError("bootstrap_samples must be at least 100")
        if self.workers < 1:
            raise ValueError("workers must be at least 1")


def _redistribute_load(adjacency: np.ndarray, current_load: np.ndarray,
                       capacity: np.ndarray, failed_node: int, active: np.ndarray,
                       threshold: float, policy: str) -> tuple[np.ndarray, float]:
    """Split carried load equally or in proportion to current destination headroom."""
    if policy not in {"naive", "capacity_aware"}:
        raise ValueError("policy must be naive or capacity_aware")
    amount = float(current_load[failed_node])
    targets = np.flatnonzero((adjacency[failed_node] > 0) & active)
    pending = np.zeros(len(capacity), dtype=float)
    if amount <= 0:
        return pending, 0.0
    if len(targets) == 0:
        return pending, amount
    if policy == "naive":
        weights = np.ones(len(targets), dtype=float)
    else:
        weights = np.maximum(threshold * capacity[targets] - current_load[targets], 0.0)
        if float(np.sum(weights)) <= 1e-12:
            weights = np.ones(len(targets), dtype=float)
    pending[targets] = amount * weights / float(np.sum(weights))
    return pending, 0.0


def _simulate_arm(adjacency: np.ndarray, capacity: np.ndarray, utilization: float,
                  initial_failed_node: int, threshold: float, max_steps: int,
                  repair_delay_steps: int, policy: str) -> dict[str, Any]:
    """Simulate one failure cascade followed by parallel repair and restoration."""
    n = len(capacity)
    baseline_load = utilization * capacity
    current = baseline_load.copy()
    active = np.ones(n, dtype=bool)
    active[initial_failed_node] = False
    initial_carried = float(current[initial_failed_node])
    routing_load = current.copy()
    current[initial_failed_node] = 0.0
    pending, unserved = _redistribute_load(
        adjacency, routing_load, capacity, initial_failed_node, active, threshold, policy
    )
    total_displaced = initial_carried
    trace = [1]
    stabilized = False
    stabilization_steps = max_steps

    for step in range(1, max_steps + 1):
        current[active] += pending[active]
        pending = np.zeros(n, dtype=float)
        overloaded = active & (current > threshold * capacity)
        if not np.any(overloaded):
            trace.append(int(np.sum(~active)))
            stabilized = True
            stabilization_steps = step
            break
        for node in np.flatnonzero(overloaded):
            carried = float(current[node])
            total_displaced += carried
            active[node] = False
            current[node] = 0.0
            restored_load = current.copy()
            restored_load[node] = carried
            node_pending, node_unserved = _redistribute_load(
                adjacency, restored_load, capacity, int(node), active, threshold, policy
            )
            pending += node_pending
            unserved += node_unserved
        trace.append(int(np.sum(~active)))

    peak_failed = max(trace)
    recovery_time = None
    if stabilized:
        # Stabilization is followed by a fixed parallel repair delay.
        trace.extend([int(np.sum(~active))] * max(0, repair_delay_steps - 1))
        recovery_time = stabilization_steps + repair_delay_steps
        active[:] = True
        current = baseline_load.copy()
        trace.append(0)

    duration = recovery_time if recovery_time is not None else max(1, len(trace) - 1)
    unavailable = float(np.sum(trace[:-1]) / (n * duration))
    return {
        "cascade": bool(peak_failed >= 2),
        "peak_failed_nodes": int(peak_failed),
        "peak_failed_node_fraction": float(peak_failed / n),
        "unavailable_service_fraction_time": unavailable,
        "stabilization_steps": int(stabilization_steps),
        "propagation_stabilized": bool(stabilized),
        "recovery_time_steps": recovery_time,
        "recovery_observed": bool(stabilized),
        "repair_delay_steps": int(repair_delay_steps),
        "unserved_load_fraction": float(unserved / max(total_displaced, 1e-12)),
        "failed_count_trace": trace,
    }


def _run_seed_rows(seed: int, cfg: CapacityRecoveryConfig) -> list[dict[str, Any]]:
    """Execute all matched topology/load scenarios for one independent seed."""
    seed_rows: list[dict[str, Any]] = []
    for family_index, family in enumerate(cfg.graph_families):
        graph_seed = int(seed * 10007 + family_index * 7919 + cfg.experiment_seed)
        baseline = _make_graph(np.random.default_rng(graph_seed), cfg.n_nodes,
                               family, cfg.random_edge_probability)
        capacity = np.random.default_rng(graph_seed + 1).uniform(.88, 1.12, cfg.n_nodes)
        initial = int(np.random.default_rng(graph_seed + 2).integers(0, cfg.n_nodes))
        augmented = apply_redundant_dependency_intervention(
            baseline, RedundantDependencyConfig(
                additions=cfg.redundancy_additions, seed=graph_seed + 3
            )
        )["adjacency"]
        for load in cfg.load_levels:
            arms = {
                "control_naive": _simulate_arm(baseline, capacity, load, initial,
                    cfg.cascade_threshold, cfg.max_propagation_steps, cfg.repair_delay_steps, "naive"),
                "redundant_naive": _simulate_arm(augmented, capacity, load, initial,
                    cfg.cascade_threshold, cfg.max_propagation_steps, cfg.repair_delay_steps, "naive"),
                "control_capacity_aware": _simulate_arm(baseline, capacity, load, initial,
                    cfg.cascade_threshold, cfg.max_propagation_steps, cfg.repair_delay_steps, "capacity_aware"),
                "redundant_capacity_aware": _simulate_arm(augmented, capacity, load, initial,
                    cfg.cascade_threshold, cfg.max_propagation_steps, cfg.repair_delay_steps, "capacity_aware"),
            }
            seed_rows.append({
                "seed": int(seed), "family": family, "load": float(load),
                "initial_failed_node": initial,
                "baseline_edge_count": int(np.count_nonzero(baseline)),
                "augmented_edge_count": int(np.count_nonzero(augmented)),
                "arms": arms,
            })
    return seed_rows


def _execute_phase45_mig_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate a MIG v0.1-style job envelope and execute its seed partition."""
    payload = validate_phase45_seed_job(job)
    cfg = CapacityRecoveryConfig(**payload["config"])
    return _run_seed_rows(int(payload["seed"]), cfg)


def _bootstrap_contrast(rows: list[dict[str, Any]], left: str, right: str,
                        metric: str, seeds: tuple[int, ...], samples: int,
                        rng: np.random.Generator) -> dict[str, Any]:
    by_seed: dict[int, list[float]] = {int(s): [] for s in seeds}
    for row in rows:
        a, b = row["arms"][left].get(metric), row["arms"][right].get(metric)
        if a is not None and b is not None:
            by_seed[int(row["seed"])].append(float(a) - float(b))
    clusters = np.asarray([np.mean(by_seed[s]) for s in seeds if by_seed[s]], dtype=float)
    if not len(clusters):
        return {"mean_left_minus_right": None, "ci95": None, "seed_cluster_count": 0,
                "bootstrap_unit": "baseline_seed_cluster"}
    draws = np.asarray([np.mean(rng.choice(clusters, len(clusters), replace=True))
                        for _ in range(samples)])
    return {"mean_left_minus_right": float(np.mean(clusters)),
            "ci95": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))],
            "seed_cluster_count": int(len(clusters)),
            "bootstrap_unit": "baseline_seed_cluster"}


def run_capacity_aware_recovery_experiment(
    config: CapacityRecoveryConfig | None = None,
) -> dict[str, Any]:
    """Run matched topology-by-routing factorial experiment with service recovery."""
    cfg = config or CapacityRecoveryConfig()
    cfg.validate()
    rng = np.random.default_rng(cfg.experiment_seed)
    # One MIG-compatible INVOKE envelope per independent seed cluster. The
    # local process pool is the compute backend; results retain seed order.
    jobs = [build_phase45_seed_job(int(seed), asdict(cfg)) for seed in cfg.seeds]
    if cfg.workers == 1:
        seed_batches = [_execute_phase45_mig_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=cfg.workers) as executor:
            seed_batches = list(executor.map(_execute_phase45_mig_job, jobs))
    rows = [row for batch in seed_batches for row in batch]

    contrasts = {
        "topology_effect_under_naive_routing": ("redundant_naive", "control_naive"),
        "topology_effect_under_capacity_aware_routing": ("redundant_capacity_aware", "control_capacity_aware"),
        "routing_policy_effect_on_control_topology": ("control_capacity_aware", "control_naive"),
        "routing_policy_effect_on_redundant_topology": ("redundant_capacity_aware", "redundant_naive"),
    }
    contrast_results = {
        name: {metric: _bootstrap_contrast(rows, left, right, metric, cfg.seeds,
                                           cfg.bootstrap_samples, rng)
               for metric in METRICS}
        for name, (left, right) in contrasts.items()
    }

    did_results = {}
    for metric in METRICS:
        by_seed: dict[int, list[float]] = {int(s): [] for s in cfg.seeds}
        for row in rows:
            arms = row["arms"]
            vals = [arms[key].get(metric) for key in ARMS]
            if all(v is not None for v in vals):
                cn, rn, cc, rc = map(float, vals)
                by_seed[int(row["seed"])].append((rc - cc) - (rn - cn))
        clusters = np.asarray([np.mean(by_seed[s]) for s in cfg.seeds if by_seed[s]], dtype=float)
        draws = np.asarray([np.mean(rng.choice(clusters, len(clusters), replace=True))
                            for _ in range(cfg.bootstrap_samples)]) if len(clusters) else np.asarray([])
        did_results[metric] = {
            "mean_difference_in_differences": float(np.mean(clusters)) if len(clusters) else None,
            "ci95": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))] if len(draws) else None,
            "seed_cluster_count": int(len(clusters)),
            "bootstrap_unit": "baseline_seed_cluster",
        }

    def means(subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {arm: {metric: (
            float(np.mean([r["arms"][arm][metric] for r in subset
                           if r["arms"][arm].get(metric) is not None]))
            if any(r["arms"][arm].get(metric) is not None for r in subset) else None
        ) for metric in METRICS} for arm in ARMS}

    family_load = [
        {"family": family, "load": float(load), "scenario_count": len(subset),
         "arm_means": means(subset)}
        for family in cfg.graph_families for load in cfg.load_levels
        if (subset := [r for r in rows if r["family"] == family and np.isclose(r["load"], load)])
    ]
    arm_means = means(rows)
    payload = {"config": asdict(cfg), "rows": rows, "arm_means": arm_means,
               "contrasts": contrast_results, "difference_in_differences": did_results}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    return {
        "experiment": "srui_phase_4_5_capacity_aware_routing_recovery_v1",
        "research_status": "synthetic_factorial_intervention_with_simplified_repair_not_production_validation",
        "config": asdict(cfg), "scenario_count": len(rows), "arm_count": 4,
        "simulation_count": len(rows) * 4, "arms": list(ARMS),
        "arm_means": arm_means, "contrasts": contrast_results,
        "difference_in_differences": did_results, "family_load_results": family_load,
        "scenarios": rows, "sha256": digest,
        "operator_definitions": {
            "naive_routing": "Displaced load is split equally across active outgoing neighbours.",
            "capacity_aware_routing": "Displaced load is split in proportion to instantaneous destination headroom; equal split is used if all headrooms are zero.",
            "recovery": "After propagation stabilizes, all failed services are restored in parallel after a fixed repair delay; loads reset to baseline.",
            "unavailability": "Failed-service node-time divided by node count and elapsed episode duration through restoration.",
        },
        "limitations": [
            "Synthetic graphs, workloads, capacities and failures are not production calibrated.",
            "Capacity-aware routing is headroom-weighted, not hard admission control; recipients can still overload when displaced demand exceeds aggregate headroom.",
            "Only one initiating failure is injected; concurrent and common-cause failures are not modelled.",
            "Repair is a fixed parallel delay after propagation stops; queues, partial repairs, correlated repair times and re-entry transients are omitted.",
            "Restoration resets service loads to baseline and does not model traffic rebalancing or warm-up.",
            "No universal causal or production-safe routing claim is established.",
        ],
    }
