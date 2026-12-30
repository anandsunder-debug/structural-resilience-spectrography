# STEA Phase 3 — Real-World Evidence Validation Harness

## Purpose

Phase 3 evaluates whether architecture and telemetry predictors add incremental predictive value on matched, independently labelled observations. This repository change provides a reproducible evaluation intake and GitHub Actions entry point. It does **not** connect to an operational Prometheus endpoint, create labels, or train models automatically.

## Required dataset

Start from `data/stea/real_validation_dataset.template.csv`. Supply one row per matched observation with:

| Column | Meaning |
|---|---|
| `observation_id` | Unique observation key |
| `group_id` | Independent resampling unit, e.g. incident window or service/incident group |
| `timestamp` | ISO-8601 timestamp |
| `outcome_label` | Independently sourced binary outcome (0/1) |
| `architecture_probability` | Architecture-only model probability |
| `telemetry_probability` | Telemetry-only model probability |
| `combined_probability` | Combined model probability |
| `label_source_type` | `incident_record`, `slo_record`, `deployment_record`, or `external_other` |
| `label_reference` | Stable reference to the independent record (do not put secrets or personal data here) |
| `prediction_partition` | Must be `held_out_test` for every row |

At least 10 matched rows, both outcome classes, and 5 independent groups are required. All three probability columns must be finite and in [0,1].

## Independence and leakage controls

- Labels must come from an independently maintained incident, SLO, deployment, or other external outcome record. Do not derive labels from the Prometheus metrics being evaluated.
- Predictions must be produced on held-out observations. Model fitting, feature selection, calibration, and threshold selection must not use held-out labels.
- Use the same observations and label definitions for all three model families.
- Keep groups intact across model splitting and bootstrap resampling; do not treat correlated time buckets as independent samples.
- Record the model version, feature set, training window, test window, and split strategy in the experiment record maintained with the dataset.
- The runner checks declared provenance and split markers; it cannot independently prove that the model producer respected them.

## Run locally

```bash
python -m pip install -e ".[dev]"
python scripts/run_stea_validation.py --input data/stea/real_validation_dataset.csv --output stea-phase-3-result.json
```

The output reports Brier score, log loss, ROC AUC, paired incremental Brier differences, grouped bootstrap intervals, evidence state, and the input file SHA-256.

## Run from Android through GitHub

1. Add a sanitized dataset to the repository at `data/stea/real_validation_dataset.csv` (or choose its repository path in the workflow).
2. Open **Actions → STEA Phase 3 validation → Run workflow**.
3. Enter the dataset path and bootstrap sample count; run it.
4. Download the `stea-phase-3-results` artifact from the completed workflow.

Do not commit raw production telemetry, bearer tokens, customer identifiers, incident descriptions, or confidential topology. Use an approved sanitized dataset. The workflow reads a repository file; it does not accept an arbitrary file upload.

## Current boundary

The Phase 2 Prometheus intake produces observation frames with null labels and predictions by design. It also currently aggregates each named Prometheus query across returned series and applies global topology descriptors. Before claiming service-level validation, extend the observation frame to preserve service identity and series labels, define service-local architecture features, and align topology versions over time. Do not silently treat global topology descriptors as per-service features.

This harness evaluates supplied probabilities; it does not yet train architecture-only, telemetry-only, or combined models. A defensible Phase 3 result therefore requires a separately documented model-generation process and independent label provenance. Predictive contribution is not causal attribution.
