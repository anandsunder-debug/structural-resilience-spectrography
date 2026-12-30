# Structural Resilience Spectrography (SRS)

A research and computational workbench for studying structural resilience alongside time-frequency and modal signatures in dynamic systems.

> **Research status:** The engines are explicit research implementations, not validated operational metrics, causal predictors, or production control logic.

## Implemented feature engines

1. **Directed load-aware SRI** — `srs.sri.compute_directed_sri`: builds J and K under an explicit caller-to-callee convention, solves the response, calculates bounded harm and SRIload, and reports singular-value/conditioning diagnostics.
2. **Time-frequency analysis** — `srs.spectral.compute_spectral_features`: Hann-windowed STFT features including dominant frequency, centroid, normalized entropy, flatness, RMS, peak, and frame power. Includes optional missing-sample interpolation and a band-power helper.
3. **Undirected graph modes** — `srs.graph_modes.compute_graph_modes`: symmetric Laplacian eigenmodes, connected components, algebraic connectivity, spectral gap, pseudoinverse trace, and Kirchhoff index for connected graphs.

The directed SRI and undirected Laplacian engines are separate model families. Their assumptions and outputs must not be silently combined.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
streamlit run dashboard/app.py
```

## Research discipline

Declare graph directionality, operator, coupling/stress semantics, normalization, sampling cadence, missingness policy, workload model, and provenance. Compare SRI-only, spectral-only, and combined models on identical splits with null, permutation, phase-surrogate, load-only, cadence, and missingness controls. Do not interpret correlation as causation or synthetic demonstrations as production validation.

See `docs/mathematical-framework.md` for equations and precise implemented conventions; `docs/experiment-protocol.md` for evaluation discipline; and `docs/source-map.md` for upstream boundaries.

## License

See `LICENSE` and `NOTICE`. Review provenance and ownership before adding third-party or upstream code.


## Synthetic experiment harness

`srs.experiment.run_synthetic_experiment` generates deterministic directed service-network scenarios and compares SRI-only, spectral-only, and concatenated feature baselines on a shared seed-held-out split. It returns scenario records, metrics, split membership, configuration, limitations, and a SHA-256 reproducibility fingerprint. See `docs/synthetic-experiment-engine.md`.

The harness is explicitly synthetic and illustrative. Its scores are not evidence of real-world predictive performance, causality, or production readiness.


## Available results

Verified CI status and the current evidence boundary are documented in [Available implementation and CI results](docs/available-results-2026-12-30.md). CI success confirms the automated test suite passes; it is not a claim that the synthetic benchmark has been executed or that combined features outperform individual feature families.


## Automated benchmark

Run `python scripts/run_benchmark.py` to generate JSON and CSV outputs locally. GitHub Actions also runs the benchmark on relevant pushes or manually and uploads a 90-day `synthetic-benchmark-results` artifact. The benchmark compares SRI-only, spectral-only, combined, and load-only control models over repeated grouped-seed splits, with split-level percentile intervals and a training-label permutation diagnostic. See [automated benchmark documentation](docs/automated-synthetic-benchmark.md) for interpretation boundaries.


## Topology generalization and telemetry robustness

The automated benchmark now includes leave-one-topology-family-out evaluation across ring, random, star and mesh graphs, with disjoint training/test seed groups and a grid of telemetry noise and missingness conditions. Results and evidence limitations are documented in [topology generalization results](docs/topology-generalization-results-2026-12-30.md). The latest benchmark artifact is available from [GitHub Actions run #6](https://github.com/anandsunder-debug/structural-resilience-spectrography/actions/runs/52677510664).


## Adaptive structural-spectral fusion

The next-stage experiment implements leakage-aware contextual fusion using
cross-fitted SRI-only and spectral-only branch predictions. Its meta-model
conditions on load, generic topology descriptors and telemetry-quality settings,
and is evaluated on unseen seeds and held-out topology families. It is compared
with fixed concatenation and the individual branches across noise/missingness
conditions. See [adaptive fusion protocol](docs/adaptive-fusion-protocol.md).
The experiment remains synthetic and does not establish production benefit.


## Structural–Telemetry Evidence Attribution (STEA)

The new STEA evaluator compares architecture-only, telemetry-only and combined
probability predictions on matched observations. It estimates incremental
Brier-score contributions and uncertainty using a grouped bootstrap, then
returns a bounded evidence state such as structural-dominant,
telemetry-dominant, complementary evidence or insufficient evidence.

See [the STEA protocol](docs/evidence-attribution-protocol.md) and the
versioned [STEA evidence artifact schema](schemas/stea-evidence-attribution.v0.1.schema.json).
The automated synthetic benchmark exports an evidence-attribution JSON record.
This remains a synthetic research demonstration, not causal attribution or
production validation.


## STEA Phase 2: real-observation intake

The read-only Prometheus adapter and explicit directed topology loader are implemented in `srs.prometheus_adapter`. They align range-vector metrics to UTC cadence buckets, preserve missing values, calculate topology descriptors, and export a provenance-bearing observation frame. No labels or model probabilities are fabricated; downstream STEA attribution still requires independently validated predictors and an observable outcome. See [STEA Phase 2 protocol](docs/stea-phase-2-real-observation-intake.md).


## Run STEA real-observation intake

Use `python scripts/ingest_prometheus.py` to query a Prometheus-compatible endpoint and create a versioned observation frame from an explicit `caller,callee` topology CSV. The CLI accepts timezone-aware ISO-8601 bounds, a cadence, and repeatable named `--query NAME=PROMQL` arguments. Optional bearer authentication is read from `PROMETHEUS_BEARER_TOKEN` (or the variable selected with `--token-env`); credentials are not passed on the command line. See [the runnable ingestion guide](docs/stea-phase-2-running-ingestion.md). The output intentionally leaves outcome labels and model probabilities null; it is not an attribution result.

## STEA Phase 3: held-out real-observation validation

A Phase 3 evaluation harness now validates independently labelled, held-out
observations and compares architecture-only, telemetry-only and combined
probabilities using grouped bootstrap uncertainty. Start with
`data/stea/real_validation_dataset.template.csv`; follow the
[Phase 3 validation guide](docs/stea-phase-3-validation-harness.md). Run it
locally with `scripts/run_stea_validation.py` or from Android via **Actions →
STEA Phase 3 validation → Run workflow**. Results are uploaded as a 30-day
workflow artifact. Only sanitized, approved data should be committed.

The harness evaluates supplied predictions; it does not train models or prove
label independence. Service-level validation still requires a label-preserving
Prometheus observation frame and service-local architecture features. The
current Phase 2 adapter aggregates series and applies global topology features,
so it must not yet be interpreted as service-level evidence.

### Service-level STEA observation frame v0.2

The Prometheus adapter now has an opt-in `--service-level` mode that preserves
the configured service label, emits one record per service and cadence bucket,
retains missing service/metric observations, and calculates directed
service-local topology descriptors. See the
[service-level v0.2 protocol](docs/stea-service-level-observation-frame-v0.2.md)
and [v0.2 schema](schemas/stea-observation-frame.v0.2.schema.json).
The original v0.1 aggregate mode remains available for backward compatibility.
This is still observation intake only: labels and predictions remain null.


## Phase 4.1: Group A redundant dependencies

The controlled intervention engine includes `srs.interventions.apply_redundant_dependency_intervention`, which creates a deterministic Group A topology by adding explicit directed dependencies while preserving every original edge and weight. The baseline topology must be retained as the paired control. This stage generates interventions only; it does not simulate resilience outcomes or estimate causal effects. See [Group A protocol](docs/phase-4-1-group-a-redundant-dependencies.md).


## Phase 4.3: spectral sensitivity under intervention

The Phase 4.3 engine reconstructs matched Phase 4.2 Control and Group A
topologies and quantifies pre/post structural changes. It reports the directed
adjacency spectral radius separately from symmetrized combinatorial-Laplacian
descriptors (algebraic connectivity, largest eigenvalue, component count),
degree concentration, eigenvector localization and single-edge perturbation
sensitivity. Descriptive associations with Phase 4.2 failure-burden deltas are
reported by topology/load condition. Run locally with
`python scripts/run_spectral_sensitivity.py --input phase-4-2-results.json`,
or use **Actions → phase-4-3-spectral-sensitivity → Run workflow**.
See [Phase 4.3 protocol](docs/phase-4-3-spectral-sensitivity.md).

All Phase 4.3 results remain synthetic and descriptive. Symmetrized Laplacian
metrics discard edge direction; correlations are unadjusted and not causal.


## Phase 4.4: topology/load-conditioned intervention analysis

Phase 4.4 estimates paired Group A-minus-Control effects overall and by
topology/load cell for cascade, failed-node fraction, unavailable-service
fraction and stabilization steps. It uses seed-cluster bootstrap intervals,
fits descriptive topology/load/spectral interaction models, and compares
topology/load-only versus spectral-augmented models using grouped seed-held-out
cross-validation. Positive held-out error improvement means spectral deltas
add predictive value beyond topology and load in the synthetic simulator.

Run with
`python scripts/run_phase44_analysis.py --input phase-4-3-spectral-sensitivity.json`
or from Android via **Actions → phase-4-4-conditioned-intervention-analysis →
Run workflow**. The workflow regenerates matched Phase 4.2 and Phase 4.3 inputs
and uploads all three result files as a 90-day artifact.

See the [Phase 4.4 protocol](docs/phase-4-4-conditioned-intervention-analysis.md).
All estimates remain simulator-specific; regression associations are not causal
mediation and held-out seed performance is not real-system validation.


## Phase 4.5: capacity-aware structural intervention and recovery

Phase 4.5 implements a matched 2×2 experiment crossing topology (original
versus one added dependency) with routing policy (equal split versus
headroom-weighted capacity-aware split). It adds an explicit propagation,
repair-delay and service-restoration sequence, and reports topology effects
under each routing policy, routing-policy effects, difference-in-differences,
and seed-cluster bootstrap intervals.

Run with:
python scripts/run_phase45_capacity_recovery.py --seeds 100 --bootstrap-samples 1000 --repair-delay-steps 3

Or from Android via Actions → phase-4-5-capacity-aware-recovery → Run workflow.
The workflow uploads a 90-day JSON artifact.

Capacity-aware routing is headroom-weighted rather than hard admission control.
Repair is a simplified parallel delay and restoration reset. The experiment is
synthetic and does not establish production-safe routing or universal causal
effects. See docs/phase-4-5-capacity-aware-routing-recovery.md.

## MIG-compatible parallel experiment execution

Phase 4.5 supports deterministic process-level parallelism across independent seed clusters. Each seed is represented by a MIG v0.1-compatible INVOKE envelope, then executed by a local process worker pool; paired contrasts and seed-cluster bootstrap remain in the parent process. See [MIG parallel execution](docs/mig-parallel-experiment-execution.md) for the runtime boundary, commands and validation requirements.
