"""Phase 4.6: reproducible serial/parallel performance benchmark."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import statistics
import time
from typing import Any

from srs.phase45_capacity_recovery import (
    CapacityRecoveryConfig,
    run_capacity_aware_recovery_experiment,
)


def _equivalence_projection(result: dict[str, Any]) -> dict[str, Any]:
    """Exclude worker-count metadata and timing-independent digest inputs."""
    return {
        "experiment": result["experiment"],
        "scenario_count": result["scenario_count"],
        "simulation_count": result["simulation_count"],
        "arms": result["arms"],
        "arm_means": result["arm_means"],
        "contrasts": result["contrasts"],
        "difference_in_differences": result["difference_in_differences"],
        "family_load_results": result["family_load_results"],
        "scenarios": result["scenarios"],
    }


def run_parallel_performance_benchmark(
    config: CapacityRecoveryConfig,
    worker_counts: tuple[int, ...] = (1, 2, 4, 8),
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure wall/CPU time and verify numerical equivalence across worker counts."""
    config.validate()
    if not worker_counts or any(w < 1 for w in worker_counts):
        raise ValueError("worker_counts must contain positive integers")
    if len(set(worker_counts)) != len(worker_counts):
        raise ValueError("worker_counts must be unique")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    measurements: dict[str, Any] = {}
    reference: dict[str, Any] | None = None
    all_equivalent = True
    for workers in worker_counts:
        wall_times: list[float] = []
        cpu_times: list[float] = []
        outputs: list[dict[str, Any]] = []
        for _ in range(repeats):
            run_config = replace(config, workers=workers)
            cpu_start = time.process_time()
            wall_start = time.perf_counter()
            result = run_capacity_aware_recovery_experiment(run_config)
            wall_times.append(time.perf_counter() - wall_start)
            cpu_times.append(time.process_time() - cpu_start)
            outputs.append(_equivalence_projection(result))
        equivalent_within_count = all(x == outputs[0] for x in outputs[1:])
        if reference is None:
            reference = outputs[0]
        equivalent_to_serial_reference = outputs[0] == reference
        all_equivalent = all_equivalent and equivalent_within_count and equivalent_to_serial_reference
        median_wall = statistics.median(wall_times)
        measurements[str(workers)] = {
            "workers": workers,
            "repeats": repeats,
            "wall_seconds": wall_times,
            "median_wall_seconds": median_wall,
            "mean_wall_seconds": statistics.mean(wall_times),
            "process_cpu_seconds": cpu_times,
            "median_process_cpu_seconds": statistics.median(cpu_times),
            "simulations_per_second": (
                config.seeds.__len__() * len(config.graph_families)
                * len(config.load_levels) * 4 / median_wall
            ),
            "numerically_identical_across_repeats": equivalent_within_count,
            "numerically_identical_to_first_worker_count": equivalent_to_serial_reference,
        }

    baseline = measurements[str(worker_counts[0])]["median_wall_seconds"]
    for item in measurements.values():
        item["speedup_vs_first_worker_count"] = baseline / item["median_wall_seconds"]
        item["parallel_efficiency_vs_first_worker_count"] = (
            item["speedup_vs_first_worker_count"] / item["workers"]
        )
    return {
        "experiment": "srui_phase_4_6_parallel_performance_benchmark_v1",
        "research_status": "measured_local_process_pool_performance_on_github_actions_runner",
        "execution_backend": "Python ProcessPoolExecutor with MIG v0.1-compatible envelopes; no live MIG gateway",
        "config": {
            **config.__dict__,
            "seeds": list(config.seeds),
            "graph_families": list(config.graph_families),
            "load_levels": list(config.load_levels),
        },
        "worker_counts": list(worker_counts),
        "repeats": repeats,
        "scenario_count_per_run": len(config.seeds) * len(config.graph_families) * len(config.load_levels),
        "simulation_count_per_run": len(config.seeds) * len(config.graph_families) * len(config.load_levels) * 4,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "reported_cpu_count": os.cpu_count(),
        },
        "measurements": measurements,
        "numerical_equivalence_verified": all_equivalent,
        "equivalence_scope": "Exact equality of scenario traces, arm means, contrasts and difference-in-differences; worker metadata and timing excluded.",
        "interpretation_warning": "Results characterize this runner and workload only. They are not a general MIG gateway benchmark or a production capacity claim.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--repair-delay-steps", type=int, default=3)
    parser.add_argument("--worker-counts", default="1,2,4,8")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="phase-4-6-parallel-performance.json")
    args = parser.parse_args()
    if args.seeds < 5:
        parser.error("--seeds must be at least 5")
    try:
        worker_counts = tuple(int(x.strip()) for x in args.worker_counts.split(","))
    except ValueError:
        parser.error("--worker-counts must be comma-separated positive integers")
    if not worker_counts or any(w < 1 for w in worker_counts) or len(set(worker_counts)) != len(worker_counts):
        parser.error("--worker-counts must contain unique positive integers")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    config = CapacityRecoveryConfig(
        seeds=tuple(range(args.seeds)),
        bootstrap_samples=args.bootstrap_samples,
        repair_delay_steps=args.repair_delay_steps,
        workers=1,
    )
    result = run_parallel_performance_benchmark(config, worker_counts, args.repeats)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "experiment": result["experiment"],
        "numerical_equivalence_verified": result["numerical_equivalence_verified"],
        "simulation_count_per_run": result["simulation_count_per_run"],
        "measurements": result["measurements"],
        "output": str(target),
    }, indent=2, sort_keys=True))
    if not result["numerical_equivalence_verified"]:
        raise SystemExit("Numerical equivalence failed across worker counts or repeats")


if __name__ == "__main__":
    main()
