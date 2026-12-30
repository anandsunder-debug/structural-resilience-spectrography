# Synthetic experiment engine

The first experiment harness is implemented in `srs.experiment.run_synthetic_experiment`.

## Design

- Deterministic ring and random directed routing graphs.
- Controlled baseline load levels and one initial node outage per scenario.
- A simple overload/cascade rule produces an explicit simulated outcome label.
- Latency telemetry is generated for each scenario and transformed with the existing STFT engine.
- Directed load-aware SRI is calculated independently using the existing SRI engine.
- SRI-only, spectral-only, and concatenated-feature ridge baselines are evaluated on the same held-out seed partition.
- Results include per-scenario records, split membership, metrics, configuration, limitations, and a SHA-256 fingerprint of the generated configuration and records.

## Reproduction

```python
from srs.experiment import ExperimentConfig, run_synthetic_experiment

result = run_synthetic_experiment(ExperimentConfig())
print(result["comparisons"])
print(result["sha256"])
```

The default run uses 40 seeds, two graph families, and three load levels (240 scenarios). Seeds—not individual rows—are split to reduce leakage between scenarios generated from the same seed.

## Interpretation boundaries

This is an illustrative synthetic harness. The routing, capacity, overload, and telemetry rules are not calibrated to production systems. The current model is a simple ridge-regression baseline with one deterministic held-out split. A combined feature set is only feature concatenation; it is not a canonical fused score. Results cannot establish causality, real-world predictive performance, or production readiness.

Before drawing comparative conclusions, extend this harness with repeated grouped splits, confidence intervals, label permutations, load-only controls, phase surrogates, missingness/cadence perturbations, and independently sourced held-out traces. Report class prevalence and failures alongside every score.
