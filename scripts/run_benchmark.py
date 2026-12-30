"""Run and export the reproducible synthetic benchmark."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from srs.adaptive_fusion import run_adaptive_fusion_study
from srs.experiment import ExperimentConfig, run_robust_benchmark
from srs.evidence_attribution import run_synthetic_evidence_attribution
from srs.generalization import run_generalization_study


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
    generalization = run_generalization_study(
        ExperimentConfig(graph_families=("ring", "random", "star", "mesh")),
        noise_levels=(0.0, 0.05, 0.15),
        missing_rates=(0.0, 0.1, 0.25),
    )
    (output / "generalization.json").write_text(
        json.dumps(generalization, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (output / "generalization-summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["held_out_family", "model", "noise_std_train_feature_units", "missing_feature_rate", "accuracy", "balanced_accuracy", "brier_score", "roc_auc", "status"])
        for item in generalization["results"]:
            metrics = item.get("metrics", {})
            writer.writerow([item.get("held_out_family"), item.get("model"), item.get("noise_std_train_feature_units"), item.get("missing_feature_rate"), metrics.get("accuracy"), metrics.get("balanced_accuracy"), metrics.get("brier_score"), metrics.get("roc_auc"), item["status"]])
    adaptive = run_adaptive_fusion_study(
        ExperimentConfig(graph_families=("ring", "random", "star", "mesh")),
        noise_levels=(0.0, 0.05, 0.15),
        missing_rates=(0.0, 0.1, 0.25),
        folds=4,
    )
    (output / "adaptive-fusion.json").write_text(
        json.dumps(adaptive, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (output / "adaptive-fusion-summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["held_out_family", "model", "noise_std", "missing_rate", "accuracy", "balanced_accuracy", "brier_score", "roc_auc", "status"])
        for item in adaptive["results"]:
            metrics = item.get("metrics", {})
            writer.writerow([
                item.get("held_out_family"), item.get("model"),
                item.get("noise_std_train_feature_units"), item.get("missing_feature_rate"),
                metrics.get("accuracy"), metrics.get("balanced_accuracy"),
                metrics.get("brier_score"), metrics.get("roc_auc"), item["status"],
            ])
    evidence = run_synthetic_evidence_attribution(
        ExperimentConfig(graph_families=("ring", "random", "star", "mesh")),
        bootstrap_samples=1000,
    )
    (output / "evidence-attribution.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "evidence_attribution_state": evidence["evidence_state"],
        "evidence_attribution_sample_count": evidence["sample_count"],
        "row_count": result["row_count"],
        "generalization_rows": len(generalization["results"]),
        "adaptive_fusion_rows": adaptive["evaluated_rows"],
        "repeats": result["repeats"],
        "permutation_control": result["permutation_control"],
        "sha256": result["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
