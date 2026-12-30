# Phase 4.2 — Matched Control vs Group A

## Research question

Under the same baseline topology, capacity vector, initially failed service and
workload, does adding redundant directed dependencies change failure
propagation and service unavailability in the declared synthetic simulator?

## Matching

- Control: original baseline adjacency.
- Group A: the same adjacency with the configured additional dependencies.

For every seed/family/load tuple, both arms reuse the same baseline graph,
capacity vector, initially failed node, load, cascade threshold and step limit.
Only the adjacency intervention differs.

## Simulator semantics

Rows are callers and columns are callees. Each service starts with carried load
equal to utilization multiplied by its capacity. The initial failed service's
carried load is redistributed across outgoing neighbours proportionally to edge
weights. Any active recipient exceeding threshold times capacity fails in the
next wave and redistributes its carried load. Each service fails at most once.
Propagation stops when no new overload occurs or the step limit is reached.

Group A's added edges are assumed to be eligible failover destinations in this
abstract simulator. This simplifying assumption is not a claim about real
dependency health, compatibility, routing policy or spare capacity.

## Outcomes

- Cascade indicator: at least two services fail, including the initial failure.
- Failed-node fraction: final failed services divided by total services.
- Unavailable-service fraction over propagation trace: mean failed-service
  fraction across recorded waves.
- Stabilization steps: propagation waves until no new overload is found.

**Stabilization is not recovery.** This phase has no repair or restoration model,
so it does not report recovery time.

Paired differences are Group A minus Control. Negative values favour Group A
for cascade probability, failed-node fraction and unavailability. Negative
stabilization-step differences indicate faster cessation of propagation, not
restoration of service.

## Uncertainty and reproducibility

The bootstrap resamples baseline seed clusters, preserving paired scenario
differences within each seed. The percentile intervals quantify variability
across the configured synthetic seed population, not uncertainty for production
systems.

Run:

    python scripts/run_intervention_experiment.py --seeds 100 --bootstrap-samples 2000

The JSON result includes scenario records, family/load summaries, paired
estimates and intervals, configuration, limitations and a SHA-256 fingerprint.

## Evidence boundary

This is a synthetic simulator experiment. It is not production validation and
does not establish a universal causal effect of adding dependencies. Results
depend on load-splitting and capacity assumptions. Concurrent/common-cause
failures, path independence, routing eligibility, latency costs, repair and
recovery are outside this phase.
