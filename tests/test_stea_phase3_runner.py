import csv
from pathlib import Path

import pytest

from scripts.run_stea_validation import load_dataset


def write_dataset(path: Path, rows):
    fields = [
        "observation_id", "group_id", "timestamp", "outcome_label",
        "architecture_probability", "telemetry_probability", "combined_probability",
        "label_source_type", "label_reference", "prediction_partition",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def valid_rows():
    rows = []
    for i in range(20):
        y = i % 2
        rows.append({
            "observation_id": f"obs-{i}", "group_id": f"incident-{i // 2}",
            "timestamp": f"2026-12-01T00:{i:02d}:00Z", "outcome_label": y,
            "architecture_probability": 0.8 if y else 0.2,
            "telemetry_probability": 0.75 if y else 0.25,
            "combined_probability": 0.9 if y else 0.1,
            "label_source_type": "incident_record", "label_reference": f"INC-{i // 2}",
            "prediction_partition": "held_out_test",
        })
    return rows


def test_loads_valid_held_out_dataset(tmp_path):
    path = tmp_path / "dataset.csv"
    write_dataset(path, valid_rows())
    result = load_dataset(path)
    assert result["row_count"] == 20
    assert result["group_count"] == 10
    assert len(result["sha256"]) == 64


def test_rejects_non_test_predictions(tmp_path):
    path = tmp_path / "dataset.csv"
    rows = valid_rows()
    rows[0]["prediction_partition"] = "train"
    write_dataset(path, rows)
    with pytest.raises(ValueError, match="held_out_test"):
        load_dataset(path)


def test_rejects_missing_label_reference(tmp_path):
    path = tmp_path / "dataset.csv"
    rows = valid_rows()
    rows[0]["label_reference"] = ""
    write_dataset(path, rows)
    with pytest.raises(ValueError, match="independent label source"):
        load_dataset(path)


def test_rejects_duplicate_observation_ids(tmp_path):
    path = tmp_path / "dataset.csv"
    rows = valid_rows()
    rows[1]["observation_id"] = rows[0]["observation_id"]
    write_dataset(path, rows)
    with pytest.raises(ValueError, match="unique"):
        load_dataset(path)
