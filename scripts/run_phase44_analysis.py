"""Run Phase 4.4 conditioned intervention analysis on Phase 4.3 JSON."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from srs.phase44_analysis import run_phase44_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Phase 4.3 spectral sensitivity JSON")
    parser.add_argument("--output", default="phase-4-4-conditioned-analysis.json")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=20261230)
    args = parser.parse_args()
    result = run_phase44_analysis(
        json.loads(Path(args.input).read_text(encoding="utf-8")),
        bootstrap_samples=args.bootstrap_samples,
        folds=args.folds,
        random_seed=args.random_seed,
    )
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "experiment": result["experiment"],
        "research_status": result["research_status"],
        "scenario_count": result["scenario_count"],
        "seed_count": result["seed_count"],
        "input_phase43_sha256": result["input_phase43_sha256"],
        "sha256": result["sha256"],
        "predictive_comparison": result["predictive_comparison"],
        "output": str(target),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
