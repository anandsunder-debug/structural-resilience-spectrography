"""Generate an explicitly synthetic Phase 4.7 harness smoke test.

This validates CSV parsing, temporal group splitting, model fitting and reporting.
It is not real-observation evidence and must never be cited as such.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from srs.phase47_validation import load_phase47_dataset, run_phase47_validation


def generate(path: Path, *, seed: int = 4701) -> None:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    columns = [
        "observation_id", "service_id", "timestamp", "group_id",
        "outcome_label", "label_source_type", "label_reference",
        "arch__service_in_degree", "arch__service_out_degree",
        "arch__service_degree_fraction", "arch__sri_load",
        "telemetry__request_rate", "telemetry__p95_latency_ms",
        "telemetry__error_rate", "telemetry__cpu_utilization",
        "telemetry__memory_utilization",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for group_index in range(12):
            group = f"synthetic_group_{group_index:02d}"
            timestamp = (start + timedelta(days=group_index)).isoformat()
            for row_index in range(4):
                latent = rng.normal()
                label = int((latent + 0.45 * (row_index - 1.5)) > 0)
                writer.writerow({
                    "observation_id": f"synthetic_obs_{group_index:02d}_{row_index}",
                    "service_id": f"service_{row_index:02d}",
                    "timestamp": timestamp,
                    "group_id": group,
                    "outcome_label": label,
                    "label_source_type": "external_other",
                    "label_reference": "SYNTHETIC_GENERATOR_ONLY_NOT_AN_INCIDENT_RECORD",
                    "arch__service_in_degree": round(float(rng.uniform(0, 6)), 6),
                    "arch__service_out_degree": round(float(rng.uniform(0, 6)), 6),
                    "arch__service_degree_fraction": round(float(rng.uniform(0, 1)), 6),
                    "arch__sri_load": round(float(0.5 + 0.2 * latent + rng.normal(0, .1)), 6),
                    "telemetry__request_rate": round(float(100 + 20 * latent + rng.normal(0, 8)), 6),
                    "telemetry__p95_latency_ms": round(float(150 + 35 * latent + rng.normal(0, 12)), 6),
                    "telemetry__error_rate": round(float(max(0, .01 + .015 * latent + rng.normal(0, .004))), 6),
                    "telemetry__cpu_utilization": round(float(np.clip(.55 + .12 * latent + rng.normal(0, .05), 0, 1)), 6),
                    "telemetry__memory_utilization": round(float(np.clip(.6 + .08 * latent + rng.normal(0, .04), 0, 1)), 6),
                })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="phase47-synthetic-smoke.csv")
    parser.add_argument("--output", default="phase47-synthetic-smoke-results.json")
    parser.add_argument("--bootstrap-samples", type=int, default=200)
    args = parser.parse_args()
    csv_path, output_path = Path(args.csv), Path(args.output)
    generate(csv_path)
    dataset = load_phase47_dataset(csv_path)
    result = run_phase47_validation(dataset, bootstrap_samples=args.bootstrap_samples)
    result["research_status"] = "SYNTHETIC_SMOKE_TEST_ONLY_NOT_REAL_WORLD_VALIDATION"
    result["synthetic_fixture"] = {
        "generator": "scripts/phase47_synthetic_smoke.py",
        "seed": 4701,
        "purpose": "pipeline mechanics only",
        "label_reference": "SYNTHETIC_GENERATOR_ONLY_NOT_AN_INCIDENT_RECORD",
    }
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["research_status"],
        "csv": str(csv_path),
        "result": str(output_path),
        "rows": result["dataset"]["rows_total"],
        "groups": result["dataset"]["groups_total"],
        "split": result["split"],
        "metrics": result["metrics"],
    }, indent=2))


if __name__ == "__main__":
    main()
