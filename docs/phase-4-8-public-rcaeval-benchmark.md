# Phase 4.8 — Public benchmark of structural contribution to root-cause localization

## Research question

Does adding structural evidence, reconstructed from pre-injection service-call traces,
improve root-cause service localization over telemetry-only evidence on held-out
microservice fault-injection cases?

## Public dataset

Use RCAEval RE2-OB (Online Boutique): 90 controlled failure cases, six injected
fault types, metrics, logs, traces, injection timestamps and annotated root-cause
services. The benchmark is distributed at
https://huggingface.co/datasets/phamquiluan/RCAEval and described at
https://zenodo.org/records/14590730 (DOI 10.5281/zenodo.14590730).

The dataset's root-cause labels and injection timestamps are benchmark annotations.
They are held out from feature construction. The experiment is a controlled
fault-injection study, not natural-production incident validation.

## Leakage controls

- Service topology is reconstructed exclusively from parent/child spans whose
  timestamps are strictly before the fault-injection timestamp.
- Telemetry features use the fixed 10-minute pre-injection baseline and 10-minute
  post-injection window.
- Root-cause service labels are used only as supervised targets and final scores.
- Repeated cases sharing root-cause-service × fault are assigned to the same fold.
- Scaling and imputation are fitted on training folds only.
- Structural-only, telemetry-only and combined models use identical case folds.
- Cases lacking required traces, metrics or candidate root-cause service are excluded
  and listed in the report.

## Primary outcomes

Top-1, Top-3, Top-5 root-cause localization accuracy and mean reciprocal rank.
Paired confidence intervals use root-cause-service × fault groups as bootstrap units.
The primary test is combined versus telemetry-only. Structural-only is a diagnostic
ablation, not the primary competitor.

## Execution

```bash
python -m pip install -e '.[dev]'
python -m pip install pyarrow huggingface_hub
python scripts/run_phase48_rcaeval.py --download --dataset RE2-OB
```

The GitHub Actions workflow downloads the public dataset at a recorded Hugging Face
revision and uploads a JSON evidence artifact.

## Interpretation

A positive result supports incremental root-cause localization value on RCAEval
RE2-OB only. It does not prove causal contribution, production generalization,
early-warning lead time, or improvement in service-level resilience. A null or
negative result is also a useful scientific result and must be reported unchanged.

## Citation and license

Cite Pham et al., "RCAEval: A Benchmark for Root Cause Analysis of Microservice
Systems with Telemetry Data," WWW 2025 Companion, DOI 10.5281/zenodo.14590730.
The Hugging Face dataset card reports MIT licensing. Preserve upstream attribution
and verify the applicable dataset/code license before redistribution.
