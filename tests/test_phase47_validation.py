import csv
from datetime import datetime, timezone, timedelta

import numpy as np
import pytest

from srs.phase47_validation import (
    chronological_group_split,
    load_phase47_dataset,
    run_phase47_validation,
)


def _write_dataset(path, *, crossing=False):
    columns = [
        "observation_id", "service_id", "timestamp", "group_id", "outcome_label",
        "label_source_type", "label_reference",
        "arch__degree", "arch__sri", "telemetry__latency", "telemetry__errors",
    ]
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for group in range(10):
            label = float(group % 2)
            for bucket in range(3):
                # Each group normally occupies one timestamp, with repeated service observations.
                timestamp = start + timedelta(days=group)
                if crossing and group == 4:
                    timestamp = start + timedelta(days=4 + bucket * 4)
                writer.writerow({
                    "observation_id": f"o-{group}-{bucket}",
                    "service_id": f"svc-{bucket}",
                    "timestamp": timestamp.isoformat(),
                    "group_id": f"incident-{group}",
                    "outcome_label": int(label),
                    "label_source_type": "incident_record",
                    "label_reference": f"INC-{group}",
                    "arch__degree": group % 3 + bucket * .1,
                    "arch__sri": .2 + .05 * group + .01 * bucket,
                    "telemetry__latency": 10 + 5 * group + bucket,
                    "telemetry__errors": label * 3 + bucket * .01,
                })


def test_phase47_runs_chronological_group_heldout_comparison(tmp_path):
    path = tmp_path / "pilot.csv"
    _write_dataset(path)
    dataset = load_phase47_dataset(path)
    result = run_phase47_validation(dataset, bootstrap_samples=200, seed=7)
    assert result["experiment"] == "phase_4_7_temporal_group_held_out_validation"
    assert result["split"]["training_rows"] > 0
    assert result["split"]["test_rows"] > 0
    assert result["split"]["training_time_max_epoch"] < result["split"]["test_time_min_epoch"]
    assert result["split"]["training_groups"] >= 4
    assert result["split"]["test_groups"] >= 3
    assert set(result["metrics"]) == {"architecture_only", "telemetry_only", "combined"}
    assert 0 <= result["metrics"]["combined"]["brier_score"] <= 1
    assert len(result["held_out_predictions"]["combined"]) == result["split"]["test_rows"]


def test_group_crossing_temporal_boundary_is_purged():
    timestamps = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=float)
    groups = np.array(["a", "b", "c", "d", "e", "f", "g", "h", "e", "i", "j", "k"])
    train, test, cutoff, purged = chronological_group_split(timestamps, groups, test_fraction=.3)
    assert "e" in purged
    assert not (set(groups[train]) & set(groups[test]))
    assert timestamps[train].max() < timestamps[test].min()


def test_rejects_naive_timestamps_and_missing_feature_family(tmp_path):
    path = tmp_path / "bad.csv"
    _write_dataset(path)
    rows = list(csv.DictReader(path.open()))
    rows[0]["timestamp"] = "2026-01-01T00:00:00"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="timezone"):
        load_phase47_dataset(path)


def test_rejects_insufficient_groups(tmp_path):
    path = tmp_path / "small-groups.csv"
    _write_dataset(path)
    rows = list(csv.DictReader(path.open()))
    for row in rows:
        row["group_id"] = "one-group"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="eight independent"):
        load_phase47_dataset(path)
