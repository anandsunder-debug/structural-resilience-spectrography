"""Run STEA Phase 3 evaluation on independently labelled, held-out observations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

from srs.evidence_attribution import evaluate_evidence_attribution

REQUIRED = {
    "observation_id", "group_id", "timestamp", "outcome_label",
    "architecture_probability", "telemetry_probability", "combined_probability",
    "label_source_type", "label_reference", "prediction_partition",
}
ALLOWED_LABEL_SOURCES = {"incident_record", "slo_record", "deployment_record", "external_other"}


def load_dataset(path: Path):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not REQUIRED.issubset(reader.fieldnames):
            missing = sorted(REQUIRED - set(reader.fieldnames or []))
            raise ValueError(f"dataset missing required columns: {missing}")
        rows = list(reader)
    if len(rows) < 10:
        raise ValueError("dataset must contain at least 10 matched observations")
    ids = [r["observation_id"].strip() for r in rows]
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("observation_id values must be non-empty and unique")
    groups = [r["group_id"].strip() for r in rows]
    if any(not x for x in groups):
        raise ValueError("group_id values must be non-empty")
    labels, arch, telemetry, combined = [], [], [], []
    source_types, references = set(), []
    for index, row in enumerate(rows, start=2):
        try:
            datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
            label = float(row["outcome_label"])
            pa, pt, pc = (float(row[k]) for k in (
                "architecture_probability", "telemetry_probability", "combined_probability"))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid timestamp/number on CSV line {index}: {exc}") from exc
        if label not in (0.0, 1.0):
            raise ValueError(f"outcome_label must be 0 or 1 on CSV line {index}")
        if any(not 0.0 <= p <= 1.0 for p in (pa, pt, pc)):
            raise ValueError(f"probabilities must be in [0,1] on CSV line {index}")
        if row["prediction_partition"].strip() != "held_out_test":
            raise ValueError(f"all predictions must be held_out_test; line {index} is not")
        source = row["label_source_type"].strip()
        reference = row["label_reference"].strip()
        if source not in ALLOWED_LABEL_SOURCES or not reference:
            raise ValueError(f"independent label source type and reference are required on line {index}")
        labels.append(label); arch.append(pa); telemetry.append(pt); combined.append(pc)
        source_types.add(source); references.append(reference)
    if len(set(groups)) < 5:
        raise ValueError("at least five independent group_id values are required")
    return {
        "labels": labels, "architecture": arch, "telemetry": telemetry,
        "combined": combined, "groups": groups, "sha256": digest,
        "source_types": sorted(source_types), "label_references": sorted(set(references)),
        "row_count": len(rows), "group_count": len(set(groups)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV with held-out predictions and independent outcome labels")
    parser.add_argument("--output", default="stea-phase-3-result.json")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()
    path = Path(args.input)
    data = load_dataset(path)
    result = evaluate_evidence_attribution(
        data["labels"], data["architecture"], data["telemetry"], data["combined"],
        groups=data["groups"], bootstrap_samples=args.bootstrap_samples, seed=args.seed,
    )
    result["research_status"] = "real_observation_evaluation_pending_external_review"
    result["dataset_provenance"] = {
        "input_file": path.name, "sha256": data["sha256"],
        "row_count": data["row_count"], "independent_group_count": data["group_count"],
        "label_source_types": data["source_types"],
        "label_reference_count": len(data["label_references"]),
        "prediction_partition": "held_out_test",
        "independent_label_provenance_declared_by_dataset": True,
    }
    result["limitations"].extend([
        "The runner validates declared label provenance but cannot independently verify the source system.",
        "Predictions must be generated without fitting on held-out test labels; this is a dataset producer responsibility.",
        "A real-observation result is not automatically representative of other systems or operating regimes.",
    ])
    output = Path(args.output)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "evidence_state": result["evidence_state"],
                      "sample_count": result["sample_count"], "group_count": result["independent_group_count"],
                      "dataset_sha256": data["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
