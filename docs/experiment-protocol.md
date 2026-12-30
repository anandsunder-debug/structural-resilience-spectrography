# Experiment protocol

1. Freeze dataset, graph/operator family, feature definitions, and split strategy.
2. Establish SRI-only, spectral-only, and combined baselines using identical splits.
3. Match workload and sampling conditions across comparisons.
4. Run null, label-permutation, phase-surrogate, load-only, cadence, and missingness controls where applicable.
5. Report discrimination/calibration metrics, uncertainty intervals, failure cases, and computational cost.
6. Repeat across graph families and held-out seeds; retain negative results.
7. Separate synthetic demonstrations from real held-out evaluation and independent replication.

Do not tune on the final holdout. Publish configuration, seed, hashes, and environment metadata with each result.
