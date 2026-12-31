# Phase 4.7 — Real-observation STEA validation harness

## Purpose

Phase 4.7 tests whether service-level structural features add predictive value to telemetry for independently recorded service degradation outcomes. It is an evaluation harness, not a live production integration or autonomous controller.

## Dataset contract

Start with `data/stea/phase47_real_observations.template.csv`. Each row is one service-time observation and must contain:

- `observation_id`: unique row identifier.
- `service_id`: stable service identity.
- `timestamp`: ISO-8601 timestamp with timezone.
- `group_id`: independent incident/service-window group kept intact during splitting and bootstrap.
- `outcome_label`: independently sourced binary outcome (0/1).
- `label_source_type`: incident_record, slo_record, deployment_record, or external_other.
- `label_reference`: stable, sanitized reference to the source record.
- One or more `arch__*` numeric features.
- One or more `telemetry__*` numeric features.

Blank feature cells are treated as missing and imputed using training-partition medians; missingness indicators are added. Features entirely missing in training are rejected. Labels and references must not be generated from the predictor telemetry being evaluated.

The initial template includes service-local degree descriptors and SRI as structural candidates, plus request rate, p95 latency, error rate, CPU and memory as telemetry candidates. Confirm units and feature semantics before use. Do not assume the listed names match every Prometheus installation.

## Experimental design

The harness trains three baseline logistic models:

1. Architecture-only: `arch__*`.
2. Telemetry-only: `telemetry__*`.
3. Combined: both feature families.

It uses a chronological holdout. Groups with observations on both sides of the temporal cutoff are purged entirely, preventing a group from leaking between training and test. Feature imputation and standardization are fitted only on the training partition. Regularization is fixed and declared in the output; this is a baseline comparison, not hyperparameter-tuned model selection.

The held-out test must contain both outcome classes and at least three independent groups. The input requires at least 20 rows and eight independent groups. Small pilots may produce wide intervals; report this honestly.

## Metrics and uncertainty

Reports Brier score, log loss, ROC AUC and average precision for each model. Paired Brier differences are bootstrapped by held-out `group_id`, not individual rows. Positive architecture-increment means the combined model has lower Brier score than telemetry-only; positive telemetry-increment means combined is better than architecture-only.

Lead time, event-level alert burden and calibration plots are not yet implemented. They require a separately defined incident onset and prediction horizon protocol.

## Run locally

```bash
python -m pip install -e '.[dev]'
python scripts/run_phase47_validation.py \
  --input data/stea/phase47_real_observations.csv \
  --output phase-4-7-results.json \
  --test-fraction 0.30 \
  --bootstrap-samples 2000
```

## Run from Android/GitHub Actions

1. Add an approved, sanitized dataset to the repository at `data/stea/phase47_real_observations.csv`.
2. Open Actions → Phase 4.7 real-observation validation → Run workflow.
3. Select the dataset path and parameters.
4. Download the `phase-4-7-real-observation-results` artifact.

The workflow reads a repository file; it does not accept arbitrary upload bytes. Do not commit credentials, customer identifiers, raw incident descriptions, or unapproved production telemetry.

## Evidence boundaries

- Label source and independence are declared in the dataset and require external audit; the runner cannot verify source-system truth.
- A predictive association is not causal attribution.
- The logistic models are transparent baselines, not production models.
- The experiment is only as representative as the supplied services, time period, labels and topology.
- Static topology validity and service-name mapping must be checked by the dataset producer.
- No real-world conclusion can be drawn until an approved real-observation dataset is supplied and the workflow is successfully executed.
