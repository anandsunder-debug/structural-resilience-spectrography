"""Leakage-aware Phase 4.7 validation on service-level real observations.

Fits matched architecture-only, telemetry-only and combined logistic models.
Uses a chronological holdout and purges groups crossing the split boundary.
This evaluates prediction, not causality.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED = {
    "observation_id", "service_id", "timestamp", "group_id", "outcome_label",
    "label_source_type", "label_reference",
}
ALLOWED_SOURCES = {"incident_record", "slo_record", "deployment_record", "external_other"}


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamps must include an explicit timezone")
    return parsed


def load_phase47_dataset(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    raw = path.read_bytes()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED - fields
        arch_cols = sorted(x for x in fields if x.startswith("arch__"))
        telemetry_cols = sorted(x for x in fields if x.startswith("telemetry__"))
        if missing:
            raise ValueError(f"dataset missing required columns: {sorted(missing)}")
        if not arch_cols or not telemetry_cols:
            raise ValueError("dataset requires at least one arch__ and one telemetry__ feature")
        rows = list(reader)
    if len(rows) < 20:
        raise ValueError("at least 20 service-time observations are required for the pilot")
    ids = [r["observation_id"].strip() for r in rows]
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("observation_id values must be non-empty and unique")
    timestamps, labels, groups, services = [], [], [], []
    arch, telemetry, source_types, references = [], [], set(), set()
    for line, row in enumerate(rows, start=2):
        service, group = row["service_id"].strip(), row["group_id"].strip()
        if not service or not group:
            raise ValueError(f"service_id and group_id are required on line {line}")
        try:
            timestamp = _parse_timestamp(row["timestamp"])
            label = float(row["outcome_label"])
            a = [float(row[c]) if row[c].strip() else np.nan for c in arch_cols]
            t = [float(row[c]) if row[c].strip() else np.nan for c in telemetry_cols]
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid value on CSV line {line}: {exc}") from exc
        if label not in (0.0, 1.0):
            raise ValueError(f"outcome_label must be 0 or 1 on line {line}")
        if not np.all(np.isfinite(np.asarray(a + t)[~np.isnan(a + t)])):
            raise ValueError(f"features must be finite or blank on line {line}")
        source, reference = row["label_source_type"].strip(), row["label_reference"].strip()
        if source not in ALLOWED_SOURCES or not reference:
            raise ValueError(f"independent label source and reference required on line {line}")
        timestamps.append(timestamp.timestamp())
        labels.append(label)
        groups.append(group)
        services.append(service)
        arch.append(a)
        telemetry.append(t)
        source_types.add(source)
        references.add(reference)
    y = np.asarray(labels, dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("both outcome classes must be present")
    if len(set(groups)) < 8:
        raise ValueError("at least eight independent group_id values are required")
    return {
        "path": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "timestamps": np.asarray(timestamps, dtype=float),
        "labels": y,
        "groups": np.asarray(groups, dtype=str),
        "services": np.asarray(services, dtype=str),
        "architecture": np.asarray(arch, dtype=float),
        "telemetry": np.asarray(telemetry, dtype=float),
        "architecture_columns": arch_cols,
        "telemetry_columns": telemetry_cols,
        "source_types": sorted(source_types),
        "label_reference_count": len(references),
    }


def chronological_group_split(timestamps, groups, *, test_fraction=0.30):
    """Chronological holdout; discard groups with rows on both sides of cutoff."""
    if not 0.15 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.15 and 0.5")
    unique_times = np.unique(timestamps)
    if len(unique_times) < 4:
        raise ValueError("at least four distinct timestamps are required")
    cutoff = float(unique_times[max(1, min(len(unique_times) - 1, int(len(unique_times) * (1-test_fraction))))])
    earlier = timestamps < cutoff
    later = ~earlier
    crossing = set(groups[earlier]) & set(groups[later])
    train = earlier & ~np.isin(groups, list(crossing))
    test = later & ~np.isin(groups, list(crossing))
    if len(set(groups[train])) < 4 or len(set(groups[test])) < 3:
        raise ValueError("temporal split leaves too few independent groups; supply a longer/richer dataset or adjust test_fraction")
    if len(np.unique(np.concatenate([groups[train], groups[test]]))) != len(set(groups[train])) + len(set(groups[test])):
        raise AssertionError("group leakage detected across temporal split")
    if np.unique(np.concatenate([timestamps[train], timestamps[test]])).size == 0:
        raise AssertionError("empty temporal split")
    if np.max(timestamps[train]) >= np.min(timestamps[test]):
        raise AssertionError("temporal ordering violated")
    if len(np.unique(np.concatenate([np.asarray([]), np.unique([])]))) < 0:
        raise AssertionError("unreachable")
    if len(np.unique(train)) < 1 or not train.any() or not test.any():
        raise ValueError("temporal split produced an empty partition")
    return train, test, cutoff, sorted(crossing)


def _design_fit(x: np.ndarray):
    medians = np.nanmedian(x, axis=0)
    if not np.all(np.isfinite(medians)):
        raise ValueError("a feature is entirely missing in the training partition")
    missing = np.isnan(x)
    filled = np.where(missing, medians, x)
    means = filled.mean(axis=0)
    scales = filled.std(axis=0)
    scales[scales < 1e-12] = 1.0
    z = (filled - means) / scales
    return np.column_stack([np.ones(len(x)), z, missing.astype(float)]), (medians, means, scales)


def _design_apply(x: np.ndarray, params):
    medians, means, scales = params
    missing = np.isnan(x)
    filled = np.where(missing, medians, x)
    return np.column_stack([np.ones(len(x)), (filled - means) / scales, missing.astype(float)])


def _fit_logistic(x: np.ndarray, y: np.ndarray, *, ridge=1.0, iterations=2500, learning_rate=0.05):
    design, params = _design_fit(x)
    beta = np.zeros(design.shape[1], dtype=float)
    penalty = np.ones_like(beta)
    penalty[0] = 0.0
    for _ in range(iterations):
        logits = np.clip(design @ beta, -30, 30)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        gradient = design.T @ (probabilities - y) / len(y) + ridge * penalty * beta / len(y)
        beta -= learning_rate * gradient
    return beta, params


def _predict(x, fitted):
    beta, params = fitted
    design = _design_apply(x, params)
    logits = np.clip(design @ beta, -30, 30)
    return 1.0 / (1.0 + np.exp(-logits))


def _auc(y, p):
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float((np.sum(pos[:, None] > neg[None, :]) + .5*np.sum(pos[:, None] == neg[None, :])) / (len(pos)*len(neg)))


def _average_precision(y, p):
    positives = int(np.sum(y == 1))
    if positives == 0:
        return None
    order = np.argsort(-p, kind="stable")
    sorted_y = y[order]
    cumulative = np.cumsum(sorted_y)
    ranks = np.arange(1, len(y) + 1)
    return float(np.sum((cumulative / ranks) * sorted_y) / positives)


def _metrics(y, p):
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    return {
        "brier_score": float(np.mean((p-y)**2)),
        "log_loss": float(-np.mean(y*np.log(clipped)+(1-y)*np.log(1-clipped))),
        "roc_auc": _auc(y, p),
        "average_precision": _average_precision(y, p),
    }


def _group_bootstrap_delta(y, p_a, p_b, groups, *, samples, seed):
    """CI for Brier(A)-Brier(B); positive means B has lower Brier."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    values = []
    for _ in range(samples):
        chosen = rng.choice(unique, len(unique), replace=True)
        idx = np.concatenate([index[g] for g in chosen])
        values.append(float(np.mean((p_a[idx]-y[idx])**2) - np.mean((p_b[idx]-y[idx])**2)))
    return {
        "mean_delta_brier": float(np.mean((p_a-y)**2) - np.mean((p_b-y)**2)),
        "ci_95_low": float(np.quantile(values, .025)),
        "ci_95_high": float(np.quantile(values, .975)),
        "bootstrap_replicates": int(samples),
        "bootstrap_unit": "independent group_id",
    }


def run_phase47_validation(dataset: dict[str, Any], *, test_fraction=.30, ridge=1.0,
                           bootstrap_samples=2000, seed=20261231):
    if bootstrap_samples < 200:
        raise ValueError("bootstrap_samples must be at least 200")
    train, test, cutoff, purged = chronological_group_split(
        dataset["timestamps"], dataset["groups"], test_fraction=test_fraction)
    y_train, y_test = dataset["labels"][train], dataset["labels"][test]
    if len(np.unique(y_train)) != 2 or len(np.unique(y_test)) != 2:
        raise ValueError("both outcome classes must occur in both train and held-out test partitions")
    if len(set(dataset["groups"][test])) < 3:
        raise ValueError("at least three independent held-out groups are required")
    feature_sets = {
        "architecture_only": dataset["architecture"],
        "telemetry_only": dataset["telemetry"],
        "combined": np.column_stack([dataset["architecture"], dataset["telemetry"]]),
    }
    predictions = {}
    model_details = {}
    for name, matrix in feature_sets.items():
        fitted = _fit_logistic(matrix[train], y_train, ridge=ridge)
        predictions[name] = _predict(matrix[test], fitted)
        model_details[name] = {"feature_count": int(matrix.shape[1]), "training_rows": int(train.sum())}
    metrics = {name: _metrics(y_test, p) for name, p in predictions.items()}
    test_groups = dataset["groups"][test]
    intervals = {
        "architecture_increment_over_telemetry": _group_bootstrap_delta(
            y_test, predictions["telemetry_only"], predictions["combined"], test_groups,
            samples=bootstrap_samples, seed=seed),
        "telemetry_increment_over_architecture": _group_bootstrap_delta(
            y_test, predictions["architecture_only"], predictions["combined"], test_groups,
            samples=bootstrap_samples, seed=seed+1),
    }
    return {
        "schema_version": "srs.phase-4-7-real-observation-validation.v0.1",
        "experiment": "phase_4_7_temporal_group_held_out_validation",
        "research_status": "real_observation_validation_harness_result_requires_external_provenance_review",
        "dataset": {
            "file": dataset["path"], "sha256": dataset["sha256"],
            "rows_total": int(len(dataset["labels"])),
            "groups_total": int(len(np.unique(dataset["groups"]))),
            "services_total": int(len(np.unique(dataset["services"]))),
            "label_source_types_declared": dataset["source_types"],
            "label_reference_count": dataset["label_reference_count"],
        },
        "split": {
            "strategy": "chronological_holdout_with_cross_boundary_group_purge",
            "cutoff_utc_epoch": cutoff,
            "test_fraction_requested": test_fraction,
            "training_rows": int(train.sum()), "test_rows": int(test.sum()),
            "training_groups": int(len(np.unique(dataset["groups"][train]))),
            "test_groups": int(len(np.unique(dataset["groups"][test]))),
            "purged_cross_boundary_groups": purged,
            "training_time_max_epoch": float(np.max(dataset["timestamps"][train])),
            "test_time_min_epoch": float(np.min(dataset["timestamps"][test])),
        },
        "models": model_details,
        "metrics": metrics,
        "paired_group_bootstrap": intervals,
        "held_out_predictions": {
            "observation_count": int(test.sum()),
            "labels": y_test.astype(int).tolist(),
            "groups": test_groups.tolist(),
            **{name: values.tolist() for name, values in predictions.items()},
        },
        "configuration": {"ridge": ridge, "bootstrap_samples": bootstrap_samples, "seed": seed},
        "limitations": [
            "Predictive comparison is not causal attribution.",
            "Independent label provenance is declared by the dataset and requires external audit.",
            "Temporal group holdout purges groups crossing the cutoff; this can reduce sample size.",
            "The logistic models and fixed regularization are a baseline, not a tuned production model.",
            "The result applies only to this dataset, service population, time window and feature contract.",
            "Lead-time and operational alert-burden evaluation require a separately specified event-window protocol.",
        ],
    }


def write_phase47_template(path: str | Path):
    columns = [
        "observation_id", "service_id", "timestamp", "group_id", "outcome_label",
        "label_source_type", "label_reference",
        "arch__service_in_degree", "arch__service_out_degree",
        "arch__service_degree_fraction", "arch__sri_load",
        "telemetry__request_rate", "telemetry__p95_latency_ms",
        "telemetry__error_rate", "telemetry__cpu_utilization",
        "telemetry__memory_utilization",
    ]
    Path(path).write_text(",".join(columns) + "\n", encoding="utf-8")


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="phase-4-7-results.json")
    parser.add_argument("--test-fraction", type=float, default=.30)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args(argv)
    dataset = load_phase47_dataset(args.input)
    result = run_phase47_validation(dataset, test_fraction=args.test_fraction,
                                    ridge=args.ridge, bootstrap_samples=args.bootstrap_samples,
                                    seed=args.seed)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": args.output, "dataset_sha256": dataset["sha256"],
                      "train_rows": result["split"]["training_rows"],
                      "test_rows": result["split"]["test_rows"],
                      "metrics": result["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
