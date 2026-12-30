"""Run Phase 4.5 capacity-aware routing and service-recovery experiment."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from srs.phase45_capacity_recovery import CapacityRecoveryConfig, run_capacity_aware_recovery_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--repair-delay-steps", type=int, default=3)
    parser.add_argument("--output", default="phase-4-5-capacity-recovery.json")
    args = parser.parse_args()
    if args.seeds < 5:
        parser.error("--seeds must be at least 5")
    result = run_capacity_aware_recovery_experiment(CapacityRecoveryConfig(
        seeds=tuple(range(args.seeds)), bootstrap_samples=args.bootstrap_samples,
        repair_delay_steps=args.repair_delay_steps,
    ))
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "experiment": result["experiment"], "research_status": result["research_status"],
        "scenario_count": result["scenario_count"], "simulation_count": result["simulation_count"],
        "sha256": result["sha256"], "arm_means": result["arm_means"],
        "contrasts": result["contrasts"], "difference_in_differences": result["difference_in_differences"],
        "output": str(target),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
