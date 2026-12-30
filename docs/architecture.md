# Architecture

## Layers
1. **Ingestion** — timestamped topology, workload, telemetry, and provenance.
2. **Structural analysis** — explicitly selected SRI operator family.
3. **Spectral analysis** — time-frequency and modal feature extraction.
4. **Alignment** — cadence normalization and missingness accounting.
5. **Evaluation** — matched SRI-only, spectral-only, and combined baselines.
6. **Workbench** — read-only experiment and evidence presentation.

## Boundaries
Keep directed and undirected graph models separate. Preserve source identity, version/commit, schema, sampling interval, and deterministic experiment identifiers. Prometheus metric co-occurrence is not, by itself, dependency evidence.

## Safety
No automated remediation or production control is implemented. Dashboard output is informational and must display evidence level and data quality.
