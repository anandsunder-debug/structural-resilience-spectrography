# Phase 4.1 — Group A: Add redundant dependencies

## Objective

Create a reproducible structural treatment that adds a specified number of
directed dependency edges to an unchanged baseline topology. This is the first
intervention arm in the Structural Resilience Under Intervention (SRUI)
programme.

## Implementation

Use `srs.interventions.apply_redundant_dependency_intervention` with
`RedundantDependencyConfig(additions=N, seed=S)`.

- Matrix convention: row = caller/source; column = callee/target.
- The input must be a finite, non-negative square matrix with no self-loops.
- Existing edges and their weights are preserved.
- New edges are binary (weight 1.0) and cannot duplicate an existing edge.
- The default deterministic `degree_balanced` strategy prefers a source with
  lower out-degree and a target with lower in-degree; the seed breaks ties.
- The function returns a new matrix, edge list, and intervention metadata.
- Repeating the same input/configuration returns the same result.

## Experimental contract

For each baseline graph, retain the exact original adjacency as the control
(Group 0) and derive Group A from a copy. Pair both arms by baseline graph,
workload, failure seed and all later simulator settings. Do not regenerate the
baseline independently for the treatment arm.

Group A means **additional dependency edges**, not guaranteed disjoint
failover paths. A later path-aware stage must check route independence,
capacity, dependency semantics and whether the added edge is operationally
usable. No outcome simulation or causal effect estimation occurs in this
Phase 4.1 implementation.

## Example

```python
from srs.interventions import (
    RedundantDependencyConfig,
    apply_redundant_dependency_intervention,
)

group_a = apply_redundant_dependency_intervention(
    baseline_adjacency,
    RedundantDependencyConfig(additions=2, seed=2027),
)
intervened_adjacency = group_a["adjacency"]
print(group_a["edges_added"])
print(group_a["metadata"])
```

## Evidence boundary

This module generates a topology intervention only. It does not establish
improved resilience, reduced cascade probability, better recovery, or a causal
effect. Those require Phase 4.2 outcome measurement and Phase 4.4 paired
intervention analysis under matched conditions.
