# Phase 4.3 — Spectral Sensitivity Engine

## Objective
Quantify how the Phase 4.2 Group A intervention changes network spectral structure and describe how those changes co-vary with matched failure outcomes. This phase measures sensitivity; it does not assume a larger spectral gap means better resilience.

## Operators and conventions
The adjacency uses caller/source rows and callee/target columns.
1. **Directed adjacency spectral radius:** maximum absolute eigenvalue of the original weighted directed adjacency.
2. **Symmetrized Laplacian:** binary undirected support U(i,j)=1 when A(i,j)>0 or A(j,i)>0, then L=D-U. This deliberately discards direction.
3. **Algebraic connectivity:** second-smallest eigenvalue of the combinatorial Laplacian; zero indicates a disconnected symmetrized graph.
4. **Localization:** inverse participation ratio sum(v_i^4) for the unit-norm principal eigenvector of symmetrized adjacency.
5. **Local edge sensitivity:** maximum absolute lambda2 change after deleting one existing undirected edge pair from the baseline topology.

Degree statistics, edge density, component count and largest Laplacian eigenvalue are also recorded before and after intervention.

## Reproducibility
The srs.spectral_sensitivity.run_spectral_sensitivity function accepts a Phase 4.2 JSON result. It reconstructs each baseline and Group A adjacency deterministically from the recorded seed/configuration schedule and applies the same intervention. The Phase 4.2 result SHA-256 is retained in the output, alongside a Phase 4.3 SHA-256.

Run locally:
```bash
python scripts/run_spectral_sensitivity.py --input phase-4-2-results.json
```
Output defaults to phase-4-3-spectral-sensitivity.json.

## Analysis
Each matched scenario records pre/post descriptors, spectral deltas, baseline local edge sensitivity and Phase 4.2 Group A-minus-Control outcome deltas. Pearson correlations are reported for selected spectral deltas versus failed-node and unavailable-service fraction deltas. Family/load summaries expose heterogeneity.

Correlations are descriptive and unadjusted. They are not causal mediation estimates, do not establish that spectral changes explain intervention effects, and may be confounded by topology and load.

## Evidence boundaries
- All scenarios are synthetic.
- Symmetrized Laplacian metrics are not directed routing metrics.
- Edge-removal sensitivity is a mathematical perturbation, not a simulated failure or production change.
- No production calibration, real incident labels or operational validation is included.
- Stabilization is cessation of overload propagation, not service recovery.
