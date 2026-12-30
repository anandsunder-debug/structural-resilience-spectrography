# Phase 4.5 — Capacity-Aware Structural Intervention and Recovery

## Research question

Does capacity-aware redistribution change the resilience effect of adding a dependency, and how do effects differ when service restoration is explicitly represented?

Phase 4.5 follows the Phase 4.2–4.4 finding that an added dependency can change failure severity in topology- and load-dependent ways. It separates topology and routing policy using a matched 2×2 factorial experiment.

## Experimental design

Each scenario uses one baseline graph, capacity vector, utilization level and initiating failed node. Four arms use those same conditions:

| Arm | Topology | Routing |
|---|---|---|
| Control / naive | Original | Equal split across active outgoing neighbours |
| Redundant / naive | One added dependency | Equal split |
| Control / capacity-aware | Original | Headroom-weighted split |
| Redundant / capacity-aware | One added dependency | Headroom-weighted split |

The capacity-aware policy weights each eligible destination by instantaneous headroom: max(threshold × capacity − current load, 0). If all eligible destinations have zero headroom, it falls back to equal split. It is not hard admission control: recipients can still overload when displaced load exceeds aggregate headroom.

## Propagation and recovery

1. One service fails and its current load is redistributed.
2. Active recipients that exceed their configured threshold fail and redistribute their carried load.
3. Propagation stops when no active service is overloaded or the propagation-step limit is reached.
4. If propagation stabilizes, all failed services are restored in parallel after the configured repair delay.
5. Restoration resets service loads to baseline values.

Recovery time is the number of steps from initiating failure to full restoration. Unavailability is failed-service node-time divided by node count and elapsed episode duration through restoration. Scenarios that do not stabilize within the propagation limit are marked as not recovered; recovery time remains null.

## Estimands and uncertainty

Seed-cluster bootstrap intervals are calculated for:
- Topology effect under naive routing: redundant-naive minus control-naive.
- Topology effect under capacity-aware routing: redundant-capacity-aware minus control-capacity-aware.
- Routing-policy effect on the control topology.
- Routing-policy effect on the redundant topology.
- Difference-in-differences: whether capacity-aware routing changes the effect of adding the dependency.

The bootstrap unit is the baseline seed cluster, retaining all topology/load rows from a sampled seed. Outcomes include cascade occurrence, peak failed-node fraction, unavailable-service fraction over time, stabilization steps, recovery time and unserved-load fraction.

## Run

```bash
python scripts/run_phase45_capacity_recovery.py --seeds 100 --bootstrap-samples 1000 --repair-delay-steps 3 --output phase-4-5-capacity-recovery.json
```

Or use Actions → phase-4-5-capacity-aware-recovery → Run workflow. The workflow runs the test suite and uploads the JSON result as a 90-day artifact.

## Interpretation boundaries

- Synthetic experiment, not production calibrated.
- Capacity-aware routing is headroom-weighted, not hard admission control.
- Only one initiating failure is injected; concurrent and common-cause failures are not represented.
- Repair is a fixed parallel delay after propagation stops. Queues, partial repair, correlated repair times, warm-up and traffic rebalancing are omitted.
- Restoration resets service load to baseline; this is a simplified restoration operator.
- Bootstrap intervals quantify variability across simulator seed clusters, not uncertainty about real-world systems.
- Contrasts identify differences between encoded simulator arms; they do not establish universal causal or production effects.
