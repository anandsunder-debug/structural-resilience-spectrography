# Available implementation and CI results

**Review date:** 2026-12-30  
**Repository:** `anandsunder-debug/structural-resilience-spectrography`

## 1. CI verification

The latest GitHub Actions workflow runs for the synthetic experiment engine and its documentation completed successfully.

| Run | Commit | Result | Verified job |
|---:|---|---|---|
| #11 | `6bfd59c35022a7bb1664cd5b1abcc1012030f6a5` | Success | `pytest` |
| #10 | `2e0b7ac1b7759c6992e9c4d2d77d39d7651803f6` | Success | `pytest` |
| #9 | `08177249a57bd44d03ab71a527ed7e54ee122998` | Success | `pytest` |
| #8 | `4e92f535e3d9ecdf57ab787894748711eb3e405a` | Success | `pytest` |

For each run, the job completed environment setup, dependency installation via `pip install -e ".[dev]"`, and `python -m pytest -q` successfully. This confirms that the committed package installs and the automated test suite passes on GitHub Actions for these commits.

Run links:
- [Run #11](https://github.com/anandsunder-debug/structural-resilience-spectrography/actions/runs/52674643078)
- [Run #10](https://github.com/anandsunder-debug/structural-resilience-spectrography/actions/runs/52674635785)
- [Run #9](https://github.com/anandsunder-debug/structural-resilience-spectrography/actions/runs/52674631180)
- [Run #8](https://github.com/anandsunder-debug/structural-resilience-spectrography/actions/runs/52674620161)

## 2. Implemented and test-covered capabilities

The current repository contains:

- Directed load-aware SRI with an explicit caller-to-callee edge convention and numerical conditioning checks.
- Hann-windowed STFT telemetry features, including dominant frequency, centroid, entropy, flatness, RMS, peak and band power.
- Symmetric undirected graph-Laplacian eigenmodes and connectivity/resistance summaries.
- A deterministic synthetic experiment harness with ring and random directed routing graphs, baseline load levels, node outage/overload propagation, latency telemetry and an explicit simulated cascade label.
- Matched SRI-only, spectral-only and concatenated-feature ridge baselines, with the split performed by seed to reduce within-seed leakage.
- Reproducibility metadata and a SHA-256 fingerprint over the experiment configuration and generated scenario records.

The tests include engine-level checks, invalid-input handling, and reproducibility/split checks for the synthetic experiment harness.

## 3. What is not yet an empirical result

The successful CI runs establish software/test correctness against the assertions in the repository. They do **not** constitute a completed benchmark of the default 240-scenario experiment. No experiment output file, numerical comparison table, confidence interval, or generated benchmark artifact was produced by the CI workflow inspected for this report.

Accordingly, this report does not claim:
- that combined features outperform SRI-only or spectral-only;
- that the synthetic cascade rule represents production failure dynamics;
- that any feature predicts real incidents;
- causal attribution or production readiness.

## 4. Next evidence-producing step

Add an explicit experiment execution workflow that runs the default configuration and publishes the raw scenario records, comparison metrics, split membership, configuration and SHA-256 fingerprint as a versioned artifact. Then add repeated grouped splits, confidence intervals, label-permutation and load-only controls before interpreting relative model performance.
