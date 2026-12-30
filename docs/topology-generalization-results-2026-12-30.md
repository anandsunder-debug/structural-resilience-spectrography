# Topology generalization and telemetry robustness — 2026-12-30

## Execution status

- GitHub Actions synthetic benchmark run: [#6](https://github.com/anandsunder-debug/structural-resilience-spectrography/actions/runs/52677510664) — **success**.
- Pytest run on the same implementation commit: [#26](https://github.com/anandsunder-debug/structural-resilience-spectrography/actions/runs/52677510577) — **success**.
- Artifact: `synthetic-benchmark-results`, containing `generalization.json` and `generalization-summary.csv` alongside the original robust benchmark outputs.
- Generalization rows: 144 evaluated; no inconclusive topology/model/stress-grid cases.

## Protocol

The study evaluates four synthetic directed graph families (ring, random, star, mesh) using leave-one-family-out testing. It also uses disjoint seed groups: 28 training seeds and 12 held-out test seeds. Models train on clean scenarios from the three non-held-out families and are evaluated only on the held-out family and held-out seeds.

Four feature baselines are compared:
- SRI-only
- Spectral-only
- Combined SRI + spectral
- Load-only control

Held-out test telemetry is evaluated over Gaussian noise standard deviations of 0, 0.05 and 0.15 in training-standardized feature units, crossed with feature missingness rates of 0, 0.10 and 0.25. Missing values are imputed using the clean training-feature mean. The full grid contains 4 topologies × 4 models × 3 noise levels × 3 missingness rates = 144 evaluations.

## Clean held-out results

The table reports macro-averages across the four held-out topology families at zero added noise and zero missingness. These are descriptive averages of the four family-level test results, not confidence intervals.

| Model | Accuracy | Balanced accuracy | Brier score | ROC AUC |
|---|---:|---:|---:|---:|
| SRI-only | 0.8403 | 0.8154 | 0.1386 | 0.9319 |
| Spectral-only | **0.9167** | **0.9258** | **0.0655** | **0.9903** |
| Combined | 0.9097 | 0.9216 | 0.0659 | 0.9875 |
| Load-only control | 0.8403 | 0.8154 | 0.1386 | 0.8621 |

In this synthetic setup, spectral-only slightly exceeds the combined model on all four clean macro-averaged metrics. The combined model does not demonstrate an advantage over the spectral-only baseline.

## Combined model under telemetry corruption

Macro-averaged over the four held-out topology families:

| Noise std | Missing rate | Accuracy | ROC AUC |
|---:|---:|---:|---:|
| 0.00 | 0.00 | 0.9097 | 0.9875 |
| 0.05 | 0.10 | 0.8889 | 0.9504 |
| 0.15 | 0.25 | 0.8542 | 0.9159 |

The combined model's average accuracy and ROC AUC decline under the joint high-noise/high-missingness condition. This is a useful synthetic stress response, not a quantified real telemetry tolerance.

## Family-level observations

- Ring: all four models had ROC AUC of 1.0 on the clean held-out slice, although accuracy and Brier score differed.
- Random: spectral-only and combined performed better than SRI-only and the load-only control on clean accuracy and balanced accuracy.
- Star: SRI-only and load-only were notably weaker than spectral-only and combined; the combined model was slightly below spectral-only.
- Mesh: spectral-only and combined were close, with the same clean accuracy, balanced accuracy and Brier score.

These family-level differences show that the ranking depends on topology. They should not be generalized beyond this small synthetic family set.

## Interpretation and limitations

1. This study reduces seed leakage by using disjoint training and test seeds in addition to holding out a topology family.
2. The generated labels still come from the same illustrative synthetic cascade rules; the study is not an independent real-world validation.
3. The four topology families are limited and share some structural motifs.
4. Gaussian feature noise and mean imputation are only two simple telemetry-failure models.
5. No hyperparameter search, external dataset, confidence interval over real systems, causal analysis or operational deployment test is included.
6. The results do not justify a canonical fused SRI/spectral score. Keep the feature families separate until a larger, independently designed evaluation demonstrates stable incremental value.

## Reproducibility

The workflow artifact contains the per-scenario records, metrics summary and complete generalization JSON. The benchmark run and artifact are linked above. The original robust benchmark continues to report repeated grouped-split sensitivity and permutation diagnostics separately.


## Full corruption-grid aggregate

To complement the clean-only and selected combined-model comparisons above, the following values average each model across all nine noise/missingness settings and all four held-out topology families. They are descriptive macro-averages over 36 cells per model.

| Model | Mean accuracy across grid | Mean ROC AUC across grid | Lowest cell accuracy |
|---|---:|---:|---:|
| SRI-only | 0.8002 | 0.8726 | 0.5833 |
| Spectral-only | 0.8927 | 0.9565 | 0.8056 |
| Combined | 0.8889 | 0.9512 | 0.8056 |
| Load-only control | 0.8156 | 0.8459 | 0.5833 |

This aggregate reinforces that spectral-only is marginally ahead of combined on these generated conditions. The result argues against treating feature fusion as an automatic improvement. The lowest cell accuracy is a descriptive worst-case cell, not a robust lower confidence bound.
