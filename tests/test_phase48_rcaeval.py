import numpy as np
import pandas as pd

from srs.phase48_rcaeval import (
    _trace_epoch_seconds,
    evaluate_feature_sets,
    structural_features,
    telemetry_features,
)


def test_trace_time_normalizes_microseconds():
    values = pd.Series([1_700_000_000_000_000, 1_700_000_001_000_000])
    result = _trace_epoch_seconds(values)
    assert np.isclose(result.iloc[0], 1_700_000_000)


def test_structural_features_use_only_pre_injection_edges():
    traces = pd.DataFrame([
        {"time": 99, "traceID": "t", "spanID": "p", "parentSpanID": None, "serviceName": "front"},
        {"time": 99, "traceID": "t", "spanID": "c", "parentSpanID": "p", "serviceName": "cart"},
        {"time": 101, "traceID": "t", "spanID": "x", "parentSpanID": "c", "serviceName": "payment"},
    ])
    features = structural_features(traces, ["front", "cart", "payment"], 100)
    assert features["front"]["out_degree"] > 0
    assert features["cart"]["in_degree"] > 0
    assert features["payment"]["in_degree"] == 0


def test_telemetry_features_compare_fixed_pre_post_windows():
    metrics = pd.DataFrame({
        "time": [90, 95, 100, 105],
        "cart_cpu": [10.0, 10.0, 30.0, 30.0],
        "cart_mem": [50.0, 50.0, 55.0, 55.0],
    })
    result = telemetry_features(metrics, "cart", 100, window_seconds=10)
    assert result["mean_abs_effect_z"] > 0
    assert result["metric_count"] == 2


def test_grouped_evaluation_returns_all_three_ablation_models():
    rows = []
    for group_index in range(10):
        for repetition in range(2):
            case = f"case-{group_index}-{repetition}"
            positive = f"svc-{group_index % 3}"
            fault = f"fault-{group_index % 2}"
            for service_index in range(4):
                service = f"svc-{service_index}"
                label = int(service == positive)
                rows.append({
                    "case_id": case,
                    "group_id": f"{positive}::{fault}",
                    "service_id": service,
                    "label": label,
                    "arch__in_degree": float(service_index),
                    "arch__out_degree": float(3-service_index),
                    "arch__weighted_in_degree": float(service_index + 1),
                    "arch__weighted_out_degree": float(4-service_index),
                    "arch__pagerank": 0.25,
                    "arch__is_entry": float(service_index == 0),
                    "arch__is_leaf": float(service_index == 3),
                    "telemetry__mean_abs_effect_z": float(label * 2 + service_index * .01),
                    "telemetry__max_abs_effect_z": float(label * 3 + service_index * .01),
                    "telemetry__mean_signed_effect_z": float(label * 2),
                    "telemetry__mean_abs_relative_change": float(label),
                    "telemetry__mean_post_variability_ratio": float(service_index),
                    "telemetry__post_missing_fraction": 0.0,
                    "telemetry__metric_count": 3.0,
                })
    result = evaluate_feature_sets(rows, folds=5, bootstrap_samples=200)
    assert set(result["metrics"]) == {"telemetry_only", "structural_only", "combined"}
    assert result["case_count"] == 20
    assert result["independent_groups"] >= 5
