# Structural–Telemetry Evidence Attribution (STEA) v0.1

## Purpose

STEA evaluates whether architecture-derived evidence, telemetry-derived
evidence, or both provide useful predictive information for a predeclared
outcome. It is an attribution and evaluation layer for the SRI–Structural
Spectrography workbench. It does not infer causality and is not a production
controller.

## Relationship to Structural Spectrography

This implementation is an independent research extension in this repository.
It follows the upstream Structural Spectrography principles of declared
observer frames, cadence, provenance, missingness, controls and bounded claims.
It does not copy upstream runtime code or claim v0.1 artifact conformance.
Reference: https://github.com/InvariantDynamics/structural-spectrography-mitnc

The current input mapping is:
- Architecture: directed load-aware SRI plus graph density, degree
  heterogeneity and reciprocity.
- Telemetry: latency-derived spectral RMS, entropy, centroid, flatness and
  mean latency.
- Outcome: synthetic cascade label in the demonstration harness.

Directed load-aware SRI remains distinct from symmetric undirected Laplacian
modal features. A future adapter must declare the operator family rather than
silently combining them.

## Attribution method

Three probability models must be evaluated on the same observations:
architecture-only, telemetry-only and combined. The primary metric is Brier
score because it measures probability error and supports paired differences.

Let B_A, B_T and B_AT denote the architecture-only, telemetry-only and
combined Brier scores:

- Architecture incremental value: Δ_A = B_T − B_AT.
- Telemetry incremental value: Δ_T = B_A − B_AT.
- Architecture standalone advantage: Δ_S = B_T − B_A.

Positive Δ_A means architecture improves a telemetry model when combined.
Positive Δ_T means telemetry improves an architecture model. Positive Δ_S
means architecture-only is better than telemetry-only.

The evaluator estimates percentile confidence intervals by resampling
independent groups (for example scenario seeds, services or incident windows),
not individual rows. All predictions remain paired in each resample. A source
is not declared dominant solely from a point estimate.

## Evidence states

- complementary_evidence: both incremental Brier improvements exceed the
  predeclared minimum effect and their confidence intervals exclude zero.
- structural_contribution: architecture adds measurable value beyond
  telemetry.
- telemetry_contribution: telemetry adds measurable value beyond architecture.
- structural_dominant: architecture-only is measurably better than
  telemetry-only, without demonstrated incremental fusion benefit.
- telemetry_dominant: telemetry-only is measurably better than architecture-
  only, without demonstrated incremental fusion benefit.
- combined_model_degrades: the combined model is measurably worse than both
  single-source models.
- insufficient_evidence: paired intervals do not establish a distinction.

The minimum effect defaults to 0.005 Brier points and must be predeclared
before confirmatory evaluation. The output retains point estimates, intervals,
sample count and independent group count.

## Leakage and measurement safeguards

- Generate predictions out-of-sample; do not evaluate in-sample fitted scores.
- Use identical labels, rows, observer frame and prediction windows for all
  three models.
- Keep groups intact across train/test partitions and bootstrap resampling.
- Align topology and telemetry timestamps before feature extraction.
- Preserve missingness masks; never silently encode missing observations as
  zero.
- Record source provenance, feature schema, units, cadence, transform version,
  observer frame and split membership.
- Include flat-telemetry, load-only, randomized and ablated baselines in
  confirmatory studies.
- Treat calibration and class prevalence explicitly; report Brier and log
  loss alongside balanced accuracy and ROC AUC.

## Synthetic demonstration

The function run_synthetic_evidence_attribution trains the three ridge models
on seed-disjoint synthetic scenarios and evaluates them on held-out seeds.
Its grouped bootstrap unit is the scenario seed. The default experiment is
illustrative only; no real operational data or production claim is implied.

Run:

```bash
python -c "from srs.evidence_attribution import run_synthetic_evidence_attribution; import json; print(json.dumps(run_synthetic_evidence_attribution(), indent=2))"
```

## Artifact and integration boundary

The emitted record uses stea-evidence-attribution.v0.1 and includes:
- evidence state and explanation;
- matched source-only and combined metrics;
- paired deltas and grouped confidence intervals;
- sample and independent-group counts;
- observer-frame and synthetic provenance metadata;
- limitations and validation status.

This is a local extension contract, not a claim of conformance to the
upstream Structural Spectrography field-series.v0.1 or control-report.v0.1
schemas. A later adapter should validate source artifacts against the upstream
schemas before generating STEA records.

## Research status

The evaluator and tests are implemented. The synthetic demonstration is
included in the automated benchmark; external validation on timestamp-aligned
telemetry and topology observations is not yet established.
