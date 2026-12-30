# Phase 4.6 — parallel execution performance benchmark

## Research question

Does the Phase 4.5 seed-cluster workload execute faster with local process parallelism, and does parallel execution preserve the exact numerical experiment output?

## Design

- Run the same deterministic Phase 4.5 workload at each requested worker count (default: 1, 2, 4 and 8).
- Repeat each worker-count configuration (default: three runs).
- Report every wall-clock duration, median and mean wall time, parent-process CPU time, simulation throughput, speedup relative to the first worker count, and parallel efficiency.
- Verify exact equality of scenario traces, arm means, bootstrap contrasts, difference-in-differences and family/load summaries across worker counts and repeats.
- The benchmark keeps seeds, graph families, load levels, model parameters and bootstrap sample count fixed. Each worker-count run regenerates the deterministic seed jobs.

## Execution

```bash
python scripts/run_phase46_parallel_benchmark.py \
  --seeds 100 \
  --bootstrap-samples 1000 \
  --worker-counts 1,2,4,8 \
  --repeats 3 \
  --output phase-4-6-parallel-performance.json
```

GitHub Actions can run the same benchmark from the Actions tab using the `phase-4-6-parallel-performance-benchmark` workflow. Its JSON artifact is retained for 90 days.

## Metrics

For worker count (w), median elapsed time (T_w), and baseline worker count (w_0):

- Speedup: (S_w = T_{w_0}/T_w)
- Parallel efficiency relative to baseline: (E_w = S_w/(w/w_0)). The default baseline is one worker.
- Simulation throughput: four arms × seed clusters × topology families × load levels divided by median wall time.

The report also captures Python/platform/runner CPU-count metadata. Parent-process CPU time is not aggregate child-process CPU time, and the workflow does not claim aggregate worker memory. Wall time is the primary performance measure.

## Evidence boundaries

This is a benchmark of Python `ProcessPoolExecutor` on the GitHub Actions runner using MIG v0.1-compatible message envelopes. It does **not** benchmark a live MIG gateway or prove MIG distributed scheduling performance. Results are runner- and workload-specific. Exact numerical equivalence is required; if it fails, the command exits non-zero. No performance numbers are claimed until the workflow artifact is generated and inspected.
