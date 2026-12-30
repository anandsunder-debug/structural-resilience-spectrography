"""Run Phase 4.5 capacity-aware routing and service-recovery experiment."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from srs.phase45_capacity_recovery import CapacityRecoveryConfig, run_capacity_aware_recovery_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--repair-delay-steps", type=int, default=3)
    parser.add_argument("--workers", type=int, default=0, help="Process workers; 0 selects up to 8 available cores")
    parser.add_argument("--output", default="phase-4-5-capacity-recovery.json")
    args = parser.parse_args()
    if args.seeds < 5:
        parser.error("--seeds must be at least 5")
    if args.workers < 0:
        parser.error("--workers must be >= 0")
    workers = args.workers or max(1, min(8, os.cpu_count() or 1, args.seeds))
    result = run_capacity_aware_recovery_experiment(CapacityRecoveryConfig(
        seeds=tuple(range(args.seeds)), bootstrap_samples=args.bootstrap_samples,
        repair_delay_steps=args.repair_delay_steps, workers=workers,
    ))
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "experiment": result["experiment"], "research_status": result["research_status"],
        "scenario_count": result["scenario_count"], "simulation_count": result["simulation_count"],
        "sha256": result["sha256"], "arm_means": result["arm_means"],
        "workers": workers, "execution_contract": "MIG v0.1-compatible local process pool",
        "contrasts": result["contrasts"], "difference_in_differences": result["difference_in_differences"],
        "output": str(target),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
