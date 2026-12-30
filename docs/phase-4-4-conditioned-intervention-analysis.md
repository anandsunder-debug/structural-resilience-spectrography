# Phase 4.4 — topology/load-conditioned intervention analysis

## Research question

Do structural spectral perturbations explain variation in the effect of the
Group A redundant-dependency intervention after accounting for topology family
and utilization, and does that information improve held-out-seed prediction of
failure burden?

## Implemented analyses

1. **Paired intervention effects.** For cascade, failed-node fraction,
   unavailable-service fraction over the propagation trace, and stabilization
   steps, calculate Group A minus Control differences overall and in every
   topology/load cell.
2. **Seed-cluster uncertainty.** Percentile bootstrap resampling uses the
   independent baseline seed as the cluster. All topology/load rows for a
   sampled seed are retained together.
3. **Conditioned interaction model.** Descriptive OLS includes topology-family
   fixed effects, utilization, family-by-utilization terms, three spectral
   deltas (algebraic connectivity, directed adjacency spectral radius and
   principal eigenvector IPR), and each spectral delta interacted with
   utilization. Coefficient intervals use a seed-cluster bootstrap.
4. **Held-out-seed predictive comparison.** Five-fold grouped cross-validation
   compares a topology/load baseline against the same model augmented with
   spectral deltas and spectral-delta-by-load terms. All rows from a seed stay
   in one fold. RMSE and MAE improvements are baseline error minus augmented
   error; positive values favour the spectral-augmented model.

## Run

~~~bash
python scripts/run_phase44_analysis.py \
  --input phase-4-3-spectral-sensitivity.json \
  --output phase-4-4-conditioned-analysis.json \
  --bootstrap-samples 1000 \
  --folds 5
~~~

The GitHub Actions workflow `phase-4-4-conditioned-intervention-analysis` runs
the matched Phase 4.2 experiment, Phase 4.3 spectral reconstruction, and this
Phase 4.4 analysis. It uploads all three JSON outputs as a 90-day artifact.

## Interpretation rules

- A positive Group A minus Control difference means greater burden for the
  failure/unavailability outcomes. For stabilization steps it means more steps
  before propagation ceases; it is not recovery time.
- Cell estimates are paired simulator intervention contrasts. Bootstrap
  intervals quantify variation across simulator seed clusters, not production
  uncertainty.
- Regression coefficients are conditional associations and are not causal
  mediation estimates.
- A positive held-out RMSE/MAE improvement means spectral descriptors reduce
  prediction error beyond topology and load in this simulator's held-out seeds.
  Negative improvement means they worsen prediction.
- No p-values or causal claims are emitted. The analysis does not prove
  production generalization, real-system mechanism, or that spectral metrics
  are intervention targets.

## Evidence boundaries

All data are synthetic and inherited from Phase 4.2/4.3 assumptions: one initial
failure per scenario, simplified directed load redistribution, fixed capacity
and threshold rules, no concurrent/common-cause failures, no service repair or
restoration, and no production routing, health, compatibility or latency
constraints. The spectral features are reconstructed from configured graphs;
the symmetrized Laplacian discards direction while directed spectral radius is
computed separately. Independent real-system outcomes and service-level
validation remain future work.
