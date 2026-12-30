# MIG-compatible parallel experiment execution

## Purpose

This integration uses MIG v0.1 message-envelope concepts to identify, correlate
and validate experiment work items, while using Python process workers to
execute independent seed clusters concurrently.

It is deliberately additive: the Phase 4.5 simulator, four factorial arms,
paired scenario construction, bootstrap implementation and outcome definitions
are unchanged.

## Execution model

- One work item is created per independent baseline seed.
- Each work item uses a MIG v0.1-style INVOKE envelope with
  `mig_version`, `message_id`, `tenant_id`, `idempotency_key`,
  `deadline_ms`, `meta`, a capability name and a payload.
- The capability is `srs.experiments.phase45.run_seed`.
- A local `ProcessPoolExecutor` executes seed clusters in parallel.
- Results are collected in input-seed order, then the existing paired
  contrasts and seed-cluster bootstrap run once in the parent process.
- Seed-derived graph, capacity and failure-node generation remain deterministic.
  Serial and parallel modes must return identical numerical results.

## Run

Serial baseline:

```bash
python scripts/run_phase45_capacity_recovery.py --seeds 100 --workers 1
```

Parallel execution:

```bash
python scripts/run_phase45_capacity_recovery.py --seeds 100 --workers 4
```

When `--workers 0` is supplied, the CLI selects up to eight local workers,
bounded by the number of seeds and available CPU cores. The GitHub Actions
workflow exposes a `workers` input (default four).

## What MIG does and does not do here

This is a MIG-compatible experiment job envelope and local parallel worker
pilot, not a claim of full MIG gateway conformance or a live connection to
`migd`. The inspected MIG v0.1 reference runtime currently registers a
default demonstration capability and its generic Invoke path returns an echo
payload; it does not yet dispatch arbitrary Python experiment capabilities to
external workers. Therefore, sending simulation jobs to that Invoke endpoint
would not execute the SRS simulation.

A later distributed phase can connect the same capability contract to a
dedicated worker service or a broker-backed worker pool after the execution
semantics, acknowledgements, retry/idempotency handling and cancellation
contract are implemented and tested. MIG's HTTP/gRPC/NATS bindings can then
carry the same work-item envelope without changing the experiment model.

## Performance and evidence boundaries

MIG message standardization is not itself a compute accelerator. Expected
speedup in this phase comes from process-level parallelism across independent
seed clusters. Actual speedup depends on CPU core availability, process startup,
memory pressure and workload size; it must be measured against the one-worker
baseline. No speedup percentage is claimed by this change.

The existing seed-cluster bootstrap remains serial and unchanged. This avoids
changing random-number consumption or the inferential unit. No scenario is
dropped or reweighted, and the numerical equivalence test protects this
invariant.

## Attribution

MIG protocol concepts are implemented from the published MIG v0.1 message
contract as a small independent adapter. No MIG source code is copied or
vendored. See https://github.com/InvariantDynamics/mig and its RFC
`rfc/MIG-0001.md`. Review the upstream repository's current license and
NOTICE before any future source-code vendoring or redistribution.
