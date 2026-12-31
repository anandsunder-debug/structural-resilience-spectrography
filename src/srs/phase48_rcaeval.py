"""Phase 4.8 public benchmark: structural evidence vs telemetry-only RCA.

Uses RCAEval RE2-OB fault-injection cases. Topology is reconstructed only from
pre-injection trace spans. Telemetry features use the benchmark's standard
10-minute pre/post injection window. Root-cause labels are held out from
feature construction and used only for supervised training/evaluation.

This is controlled fault-injection evidence, not natural-production validation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


WINDOW_SECONDS = 600
FEATURE_NAMES = [
    "in_degree", "out_degree", "weighted_in_degree", "weighted_out_degree",
    "pagerank", "is_entry", "is_leaf",
]
TELEMETRY_NAMES = [
    "mean_abs_effect_z", "max_abs_effect_z", "mean_signed_effect_z",
    "mean_abs_relative_change", "mean_post_variability_ratio",
    "post_missing_fraction", "metric_count",
]


def _trace_epoch_seconds(values: pd.Series) -> pd.Series:
    """Normalize Unix seconds/milliseconds/microseconds/nanoseconds to seconds."""
    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return numeric
    magnitude = float(valid.abs().median())
    divisor = 1.0
    if magnitude >= 1e17:
        divisor = 1e9
    elif magnitude >= 1e14:
        divisor = 1e6
    elif magnitude >= 1e11:
        divisor = 1e3
    return numeric / divisor


def telemetry_features(metrics: pd.DataFrame, service: str, inject_time: float,
                       *, window_seconds: int = WINDOW_SECONDS) -> dict[str, float]:
    """Summarize each service's pre/post metric changes without using labels."""
    if "time" not in metrics.columns:
        raise ValueError("metrics.parquet must contain a time column")
    columns = [c for c in metrics.columns if isinstance(c, str) and c.startswith(service + "_")]
    pre_mask = (metrics["time"] >= inject_time - window_seconds) & (metrics["time"] < inject_time)
    post_mask = (metrics["time"] >= inject_time) & (metrics["time"] < inject_time + window_seconds)
    pre, post = metrics.loc[pre_mask, columns], metrics.loc[post_mask, columns]
    effects, relatives, variability, missing = [], [], [], []
    for column in columns:
        before = pd.to_numeric(pre[column], errors="coerce").to_numpy(dtype=float)
        after = pd.to_numeric(post[column], errors="coerce").to_numpy(dtype=float)
        before = before[np.isfinite(before)]
        after_finite = after[np.isfinite(after)]
        missing.append(1.0 - (len(after_finite) / max(len(after), 1)))
        if not len(before) or not len(after_finite):
            continue
        baseline_mean = float(np.mean(before))
        baseline_std = float(np.std(before))
        after_mean = float(np.mean(after_finite))
        scale = max(baseline_std, abs(baseline_mean) * 0.01, 1e-8)
        effects.append((after_mean - baseline_mean) / scale)
        relatives.append((after_mean - baseline_mean) / max(abs(baseline_mean), 1e-8))
        variability.append(float(np.std(after_finite)) / scale)
    if not effects:
        return dict(zip(TELEMETRY_NAMES, [0.0, 0.0, 0.0, 0.0, 0.0,
                                         float(np.mean(missing)) if missing else 1.0,
                                         float(len(columns))]))
    return {
        "mean_abs_effect_z": float(np.mean(np.abs(effects))),
        "max_abs_effect_z": float(np.max(np.abs(effects))),
        "mean_signed_effect_z": float(np.mean(effects)),
        "mean_abs_relative_change": float(np.mean(np.abs(relatives))),
        "mean_post_variability_ratio": float(np.mean(variability)),
        "post_missing_fraction": float(np.mean(missing)) if missing else 1.0,
        "metric_count": float(len(columns)),
    }


def structural_features(traces: pd.DataFrame, services: list[str], inject_time: float,
                        *, window_seconds: int = WINDOW_SECONDS) -> dict[str, dict[str, float]]:
    """Build a directed service graph from pre-injection parent/child spans only."""
    required = {"time", "traceID", "spanID", "parentSpanID", "serviceName"}
    if not required.issubset(traces.columns):
        raise ValueError(f"traces missing columns: {sorted(required - set(traces.columns))}")
    frame = traces.copy()
    frame["_epoch_seconds"] = _trace_epoch_seconds(frame["time"])
    frame = frame[(frame["_epoch_seconds"] >= inject_time - window_seconds) &
                  (frame["_epoch_seconds"] < inject_time)]
    frame = frame.dropna(subset=["traceID", "spanID", "serviceName"])
    parent_services = {
        (str(row.traceID), str(row.spanID)): str(row.serviceName)
        for row in frame[["traceID", "spanID", "serviceName"]].itertuples(index=False)
    }
    edges: dict[tuple[str, str], int] = {}
    for row in frame[["traceID", "parentSpanID", "serviceName"]].itertuples(index=False):
        parent_id = "" if pd.isna(row.parentSpanID) else str(row.parentSpanID)
        parent_service = parent_services.get((str(row.traceID), parent_id))
        child_service = str(row.serviceName)
        if parent_service and parent_service != child_service:
            edges[(parent_service, child_service)] = edges.get((parent_service, child_service), 0) + 1

    nodes = sorted(set(services))
    outgoing = {node: {} for node in nodes}
    incoming = {node: {} for node in nodes}
    for (source, target), weight in edges.items():
        if source in outgoing and target in incoming:
            outgoing[source][target] = outgoing[source].get(target, 0) + weight
            incoming[target][source] = incoming[target].get(source, 0) + weight
    n = max(len(nodes), 1)
    rank = {node: 1.0 / n for node in nodes}
    for _ in range(40):
        updated = {node: 0.15 / n for node in nodes}
        dangling = sum(rank[node] for node in nodes if not outgoing[node])
        for node in nodes:
            updated[node] += 0.85 * dangling / n
            for target, weight in outgoing[node].items():
                total = sum(outgoing[node].values())
                if total:
                    updated[target] += 0.85 * rank[node] * weight / total
        rank = updated
    result = {}
    for node in nodes:
        result[node] = {
            "in_degree": float(len(incoming[node])) / max(n - 1, 1),
            "out_degree": float(len(outgoing[node])) / max(n - 1, 1),
            "weighted_in_degree": float(sum(incoming[node].values())),
            "weighted_out_degree": float(sum(outgoing[node].values())),
            "pagerank": float(rank[node]),
            "is_entry": float(not incoming[node]),
            "is_leaf": float(not outgoing[node]),
        }
    return result


def _feature_rows(case_id: str, fault: str, metrics: pd.DataFrame, traces: pd.DataFrame,
                  inject_time: float, root_cause_service: str) -> list[dict[str, Any]]:
    metric_columns = [c for c in metrics.columns if c != "time" and isinstance(c, str)]
    services = sorted({c.split("_", 1)[0] for c in metric_columns if "_" in c})
    if len(services) < 2 or root_cause_service not in services:
        raise ValueError(f"{case_id}: candidate services do not contain the labelled root cause")
    graph = structural_features(traces, services, inject_time)
    rows = []
    for service in services:
        row = {
            "case_id": case_id,
            "group_id": f"{root_cause_service}::{fault}",
            "service_id": service,
            "label": int(service == root_cause_service),
        }
        row.update({f"arch__{k}": v for k, v in graph.get(service, {}).items()})
        row.update({f"telemetry__{k}": v for k, v in telemetry_features(metrics, service, inject_time).items()})
        rows.append(row)
    return rows


def _fit_logistic(x: np.ndarray, y: np.ndarray, weights: np.ndarray, ridge: float = 1.0):
    medians = np.nanmedian(x, axis=0)
    medians[~np.isfinite(medians)] = 0.0
    filled = np.where(np.isnan(x), medians, x)
    means = filled.mean(axis=0)
    scales = filled.std(axis=0)
    scales[scales < 1e-9] = 1.0
    design = np.column_stack([np.ones(len(x)), (filled - means) / scales])
    beta = np.zeros(design.shape[1])
    penalty = np.ones_like(beta)
    penalty[0] = 0.0
    for _ in range(2500):
        p = 1.0 / (1.0 + np.exp(-np.clip(design @ beta, -30, 30)))
        grad = design.T @ (weights * (p - y)) / max(weights.sum(), 1e-12)
        grad += ridge * penalty * beta / max(weights.sum(), 1e-12)
        beta -= 0.05 * grad
    return beta, medians, means, scales


def _predict(x: np.ndarray, fitted) -> np.ndarray:
    beta, medians, means, scales = fitted
    filled = np.where(np.isnan(x), medians, x)
    design = np.column_stack([np.ones(len(x)), (filled - means) / scales])
    return 1.0 / (1.0 + np.exp(-np.clip(design @ beta, -30, 30)))


def _rank_metrics(predictions: dict[str, dict[str, float]], labels: dict[str, str]):
    rows = []
    for case_id, scores in predictions.items():
        ranked = sorted(scores, key=lambda service: (-scores[service], service))
        truth = labels[case_id]
        rank = ranked.index(truth) + 1
        rows.append({"case_id": case_id, "rank": rank, "candidate_count": len(ranked),
                     "top1": float(rank == 1), "top3": float(rank <= 3),
                     "top5": float(rank <= 5), "reciprocal_rank": 1.0 / rank})
    return rows


def _group_bootstrap_delta(rows: list[dict], groups: dict[str, str], left: str, right: str,
                           *, samples: int = 2000, seed: int = 4801):
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[float]] = {}
    for row in rows:
        by_group.setdefault(groups[row["case_id"]], []).append(
            float(row[left]) - float(row[right]))
    keys = sorted(by_group)
    group_means = np.asarray([np.mean(by_group[key]) for key in keys])
    draws = np.asarray([np.mean(rng.choice(group_means, len(group_means), replace=True))
                        for _ in range(samples)])
    return {
        "mean_delta": float(np.mean(group_means)),
        "ci_95_low": float(np.quantile(draws, 0.025)),
        "ci_95_high": float(np.quantile(draws, 0.975)),
        "bootstrap_unit": "root-cause-service × fault group",
        "bootstrap_groups": len(keys),
        "bootstrap_samples": samples,
    }


def evaluate_feature_sets(rows: list[dict[str, Any]], *, folds: int = 5,
                          bootstrap_samples: int = 2000, seed: int = 4801) -> dict[str, Any]:
    """Grouped CV by root-cause-service × fault; repeated injections never cross folds."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    groups = {row["case_id"]: row["group_id"] for row in rows}
    labels = {}
    case_rows: dict[str, list[dict]] = {}
    for row in rows:
        case_rows.setdefault(row["case_id"], []).append(row)
        if row["label"]:
            labels[row["case_id"]] = row["service_id"]
    unique_groups = sorted(set(groups.values()))
    if len(unique_groups) < folds:
        raise ValueError("not enough independent root-cause-service × fault groups")
    fold_of = {group: i % folds for i, group in enumerate(unique_groups)}
    feature_sets = {
        "telemetry_only": [f"telemetry__{x}" for x in TELEMETRY_NAMES],
        "structural_only": [f"arch__{x}" for x in FEATURE_NAMES],
        "combined": [f"arch__{x}" for x in FEATURE_NAMES] + [f"telemetry__{x}" for x in TELEMETRY_NAMES],
    }
    predictions = {name: {} for name in feature_sets}
    for fold in range(folds):
        train_cases = [case for case, group in groups.items() if fold_of[group] != fold]
        test_cases = [case for case, group in groups.items() if fold_of[group] == fold]
        train_rows = [r for r in rows if r["case_id"] in set(train_cases)]
        test_rows = [r for r in rows if r["case_id"] in set(test_cases)]
        if not train_rows or not test_rows:
            raise ValueError("empty grouped fold")
        y_train = np.asarray([r["label"] for r in train_rows], dtype=float)
        # Each case has total weight 1; positive and negative candidates each receive half.
        weights = np.zeros(len(train_rows), dtype=float)
        positions: dict[str, list[int]] = {}
        for i, row in enumerate(train_rows):
            positions.setdefault(row["case_id"], []).append(i)
        for case, idx in positions.items():
            positive = [i for i in idx if train_rows[i]["label"] == 1]
            negative = [i for i in idx if train_rows[i]["label"] == 0]
            for i in positive:
                weights[i] = 0.5 / max(len(positive), 1)
            for i in negative:
                weights[i] = 0.5 / max(len(negative), 1)
        for name, columns in feature_sets.items():
            x_train = np.asarray([[r[c] for c in columns] for r in train_rows], dtype=float)
            x_test = np.asarray([[r[c] for c in columns] for r in test_rows], dtype=float)
            fitted = _fit_logistic(x_train, y_train, weights)
            scores = _predict(x_test, fitted)
            by_case: dict[str, dict[str, float]] = {}
            for row, score in zip(test_rows, scores):
                by_case.setdefault(row["case_id"], {})[row["service_id"]] = float(score)
            predictions[name].update(by_case)
    metrics = {name: _rank_metrics(value, labels) for name, value in predictions.items()}
    summaries = {
        name: {key: float(np.mean([r[key] for r in value]))
               for key in ("top1", "top3", "top5", "reciprocal_rank")}
        for name, value in metrics.items()
    }
    groups_by_case = groups
    comparisons = {}
    for metric in ("top1", "reciprocal_rank"):
        for comparator in ("structural_only", "combined"):
            comparisons[f"{comparator}_minus_telemetry_{metric}"] = _group_bootstrap_delta(
                metrics[comparator], groups_by_case, metric, metric,
                samples=bootstrap_samples, seed=seed + len(comparisons))
            # Replace the zero placeholder with paired per-case differences.
            left = {r["case_id"]: r[metric] for r in metrics[comparator]}
            right = {r["case_id"]: r[metric] for r in metrics["telemetry_only"]}
            paired = [{"case_id": case, "left": left[case], "right": right[case]}
                      for case in sorted(left)]
            comparisons[f"{comparator}_minus_telemetry_{metric}"] = _group_bootstrap_delta(
                paired, groups_by_case, "left", "right",
                samples=bootstrap_samples, seed=seed + len(comparisons))
    return {
        "folds": folds,
        "grouping": "root_cause_service × fault; repeated cases remain in one fold",
        "case_count": len(labels),
        "independent_groups": len(unique_groups),
        "metrics": summaries,
        "paired_group_bootstrap": comparisons,
        "case_level_ranks": {
            name: [{"case_id": r["case_id"], "rank": r["rank"],
                    "candidate_count": r["candidate_count"]} for r in value]
            for name, value in metrics.items()
        },
    }


def run_rcaeval(root: str | Path, *, dataset: str = "RE2-OB",
                folds: int = 5, bootstrap_samples: int = 2000) -> dict[str, Any]:
    root = Path(root)
    index_path = root / "cases.parquet"
    if not index_path.is_file():
        raise FileNotFoundError(f"missing RCAEval case index: {index_path}")
    index = pd.read_parquet(index_path)
    selected = index[index["dataset"].astype(str).str.upper() == dataset.upper()]
    if selected.empty:
        raise ValueError(f"no cases found for dataset {dataset}")
    rows, exclusions = [], []
    for case in selected.to_dict("records"):
        case_id = str(case["case"])
        case_dir = root / case_id
        metric_path, trace_path = case_dir / "metrics.parquet", case_dir / "traces.parquet"
        inject_time = float(case["inject_time"])
        if not metric_path.is_file() or not trace_path.is_file():
            exclusions.append({"case_id": case_id, "reason": "missing metrics or traces"})
            continue
        metrics = pd.read_parquet(metric_path)
        traces = pd.read_parquet(trace_path)
        try:
            rows.extend(_feature_rows(case_id, str(case["fault"]), metrics, traces,
                                      inject_time, str(case["root_cause_service"])))
        except (ValueError, KeyError) as exc:
            exclusions.append({"case_id": case_id, "reason": str(exc)})
    if not rows:
        raise ValueError("no usable cases after feature extraction")
    result = evaluate_feature_sets(rows, folds=folds, bootstrap_samples=bootstrap_samples)
    index_sha = hashlib.sha256(index_path.read_bytes()).hexdigest()
    result.update({
        "schema_version": "srs.phase-4-8-public-rcaeval.v0.1",
        "experiment": "pre_injection_trace_topology_plus_telemetry_root_cause_localization",
        "evidence_class": "public_controlled_fault_injection_benchmark",
        "dataset": {
            "name": dataset,
            "source": "phamquiluan/RCAEval",
            "case_index_sha256": index_sha,
            "selected_cases": int(len(selected)),
            "evaluated_cases": int(len({r["case_id"] for r in rows})),
            "excluded_cases": exclusions,
            "topology_source": "parent/child span relationships from traces strictly before inject_time",
            "telemetry_window": "10 minutes before and 10 minutes after inject_time",
            "label_source": "RCAEval annotated root_cause_service; not used in feature construction",
        },
        "interpretation_boundary": [
            "This is root-cause service localization on controlled fault-injection cases, not natural-production incident validation.",
            "A positive result demonstrates incremental localization value on this benchmark only; it does not establish causal contribution or universal resilience prediction.",
            "The graph is an observed pre-injection trace graph, not a guaranteed complete architecture source of truth.",
            "Only cases with metrics, traces and the labelled root-cause service among metric candidates are evaluated.",
            "The primary comparison is combined versus telemetry-only under grouped cross-validation.",
        ],
    })
    return result


def download_rcaeval(data_dir: str | Path, *, dataset: str = "RE2-OB") -> Path:
    from huggingface_hub import HfApi, snapshot_download
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    revision = api.dataset_info("phamquiluan/RCAEval").sha
    prefix = dataset.lower().replace("-", "")
    snapshot_download(
        repo_id="phamquiluan/RCAEval", repo_type="dataset", revision=revision,
        allow_patterns=["cases.parquet", f"{prefix}_*/*"], local_dir=str(root),
    )
    return root


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="RE2-OB", choices=["RE2-OB"])
    parser.add_argument("--data-dir", default="data/rcaeval")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", default="phase-4-8-rcaeval-results.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args(argv)
    root = Path(args.data_dir)
    if args.download:
        root = download_rcaeval(root, dataset=args.dataset)
    result = run_rcaeval(root, dataset=args.dataset, folds=args.folds,
                         bootstrap_samples=args.bootstrap_samples)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": result["dataset"], "metrics": result["metrics"],
                      "paired_group_bootstrap": result["paired_group_bootstrap"]}, indent=2))


if __name__ == "__main__":
    main()
