"""Controlled graph interventions for Phase 4.1 structural experiments.

Group A adds explicit directed dependencies to a copy of the baseline graph.
This module mutates topology only; it does not simulate outcomes or estimate
causal effects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RedundantDependencyConfig:
    """Configuration for Group A: add redundant directed dependencies."""

    additions: int = 1
    seed: int = 0
    strategy: str = "degree_balanced"

    def validate(self, node_count: int) -> None:
        if self.additions < 1:
            raise ValueError("additions must be at least 1")
        if node_count < 3:
            raise ValueError("at least 3 nodes are required")
        if self.strategy != "degree_balanced":
            raise ValueError("unsupported strategy; expected 'degree_balanced'")


def apply_redundant_dependency_intervention(
    adjacency: Any,
    config: RedundantDependencyConfig | None = None,
) -> dict[str, Any]:
    """Return a copied adjacency matrix with deterministic new directed edges.

    The input uses caller/source rows and callee/target columns. Existing edges
    are never removed or reweighted. New edges are binary and selected from
    currently absent non-self pairs. Selection balances source out-degree and
    target in-degree; the seeded random value breaks exact ties reproducibly.

    The function deliberately does not claim that every added edge creates a
    disjoint failover path. That requires workload- and path-aware analysis in
    later phases.
    """
    cfg = config or RedundantDependencyConfig()
    matrix = np.asarray(adjacency, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError("adjacency must be finite and non-negative")
    if not np.allclose(np.diag(matrix), 0.0):
        raise ValueError("self-dependencies are not supported")
    n = matrix.shape[0]
    cfg.validate(n)

    result = matrix.copy()
    original = matrix.copy()
    rng = np.random.default_rng(cfg.seed)
    added: list[tuple[int, int]] = []
    for _ in range(cfg.additions):
        candidates = [(i, j) for i in range(n) for j in range(n)
                      if i != j and result[i, j] == 0]
        if not candidates:
            raise ValueError("requested additions exceed available absent directed edges")
        out_degree = np.count_nonzero(result, axis=1)
        in_degree = np.count_nonzero(result, axis=0)
        tie_break = rng.random(len(candidates))
        ranked = sorted(
            zip(candidates, tie_break),
            key=lambda item: (
                int(out_degree[item[0][0]]) + int(in_degree[item[0][1]]),
                int(out_degree[item[0][0]]),
                int(in_degree[item[0][1]]),
                float(item[1]),
                item[0],
            ),
        )
        source, target = ranked[0][0]
        result[source, target] = 1.0
        added.append((source, target))

    return {
        "adjacency": result,
        "intervention": "group_a_redundant_dependencies",
        "edges_added": [{"caller": source, "callee": target} for source, target in added],
        "metadata": {
            "operator_convention": "row_is_caller_column_is_callee",
            "strategy": cfg.strategy,
            "seed": cfg.seed,
            "requested_additions": cfg.additions,
            "actual_additions": len(added),
            "original_edge_count": int(np.count_nonzero(original)),
            "intervened_edge_count": int(np.count_nonzero(result)),
            "original_edges_preserved": bool(np.all((original > 0) <= (result > 0))),
            "weights_of_existing_edges_preserved": bool(
                np.array_equal(result[original > 0], original[original > 0])
            ),
            "outcome_simulation_performed": False,
            "causal_effect_estimated": False,
        },
    }
