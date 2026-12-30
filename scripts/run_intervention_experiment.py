"""Run the Phase 4.2 matched Control vs Group A synthetic experiment."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from srs.intervention_experiment import MatchedInterventionConfig, run_matched_control_group_a


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--output", default="phase-4-2-results.json")
    args = parser.parse_args()
    if args.seeds < 5:
        parser.error("--seeds must be at least 5")
    result = run_matched_control_group_a(MatchedInterventionConfig(
        seeds=tuple(range(args.seeds)), bootstrap_samples=args.bootstrap_samples
    ))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\\n", encoding="utf-8")
    print(json.dumps({
        "experiment": result["experiment"], "research_status": result["research_status"],
        "scenario_count": result["scenario_count"], "sha256": result["sha256"],
        "metrics": result["metrics"], "limitations": result["limitations"], "output": str(path),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
