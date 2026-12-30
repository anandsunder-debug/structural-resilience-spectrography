"""Run and export the reproducible synthetic benchmark."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from srs.experiment import ExperimentConfig, run_robust_benchmark


def main() -> None:
    output = Path("benchmark-results")
    output.mkdir(exist_ok=True)
    result = run_robust_benchmark(
        ExperimentConfig(),
        repeats=20,
        permutations=100,
        bootstrap_samples=1000,
    )
    (output / "benchmark.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows = result["scenario_records"]
    with (output / "scenario-records.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "seed", "family", "load", "cascade", "failed_nodes", "sri_load",
            "spectral_rms", "spectral_entropy", "spectral_centroid_hz",
            "spectral_flatness", "mean_latency",
        ])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    with (output / "metrics-summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "metric", "mean", "ci95_low", "ci95_high", "valid_splits"])
        for model, metrics in result["metrics"].items():
            for metric, values in metrics.items():
                writer.writerow([
                    model, metric, values["mean"], values["ci95"][0],
                    values["ci95"][1], values["valid_splits"],
                ])
    print(json.dumps({
        "row_count": result["row_count"],
        "repeats": result["repeats"],
        "permutation_control": result["permutation_control"],
        "sha256": result["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
