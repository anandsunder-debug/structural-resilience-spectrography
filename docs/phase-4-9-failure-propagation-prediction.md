# Phase 4.9 — Structural failure-propagation prediction

## Research question
Can topology descriptors add predictive information about which active service
will overload in the next propagation wave, using only state available before
that wave's overload decision?

## Prediction contract
- Unit: active service at a propagation wave.
- Target: whether the service exceeds the overload threshold after applying
  pending load already known at the start of that wave.
- Features: topology degree and active-neighbour descriptors; current
  utilization, headroom, pending-load fraction and neighbour utilization.
- The initiating injected service is excluded from prediction rows.
- Every feature snapshot is captured before the current wave's pending load is
  applied. The target is the subsequent overload decision.
- Train/test split holds out complete random-seed clusters.

## Comparisons
Load-only control, structural-only, telemetry-only and combined regularized
logistic models. Reported metrics are Brier score, log loss, ROC AUC and
average precision. Grouped bootstrap intervals compare combined against
telemetry and load-only Brier scores.

## Run
python scripts/run_phase49_failure_prediction.py --output phase-4-9-results.json
pytest -q

Default experiment: 80 seeds, four graph families, three load levels and 2,000
grouped bootstrap replicates. GitHub Actions runs this automatically on relevant
pushes to main and supports manual dispatch.

## Evidence boundary
This is a synthetic controlled propagation simulator, not production incident
validation or a causal topology-intervention result. Pending load is assumed
observable before the next decision; real systems may only estimate it.
Seed-held-out validation does not hold out unseen graph families. Results must
be treated as simulator-specific until independently validated on real,
time-ordered service telemetry and incident labels.
