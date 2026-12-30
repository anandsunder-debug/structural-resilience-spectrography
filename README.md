# Structural Resilience Spectrography (SRS)

A research and computational workbench for studying structural resilience alongside time-frequency and modal signatures in dynamic systems.

> **Research status:** This repository is an initial bootstrap. It is not a validated resilience metric, production runtime, or evidence of causal prediction. Results must be reported with model assumptions, data provenance, controls, and evidence level.

## Research question

Do spectral and modal features add reproducible diagnostic or predictive information beyond structural-resilience measures alone, under matched workloads and held-out evaluation?

## Scope

- Preserve distinct graph/operator assumptions in the SRI and spectrography workstreams.
- Compare SRI-only, spectral/modal-only, and combined feature sets on identical splits.
- Use null, permutation, phase-surrogate, load-only, cadence, and missingness controls.
- Keep the dashboard read-only; production actuation is out of scope.

## Repository layout

- `src/srs/`: contracts and experimental fusion boundary.
- `docs/`: research charter, mathematical framework, architecture, protocol, and roadmap.
- `dashboard/`: read-only Streamlit workbench scaffold.
- `tests/`: contract tests.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
streamlit run dashboard/app.py
```

## Research discipline

SRI load-aware directed operators and symmetric undirected Laplacian-energy formulations are not interchangeable. Each experiment must declare graph directionality, operator, normalization, sampling cadence, missingness policy, workload model, and provenance. Do not interpret correlation as causation or synthetic demonstrations as production validation.

See [`docs/source-map.md`](docs/source-map.md) for known upstream boundaries. Pin upstream versions/commits and preserve notices before importing code.

## License

See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The bootstrap carries the MITNC-1.1 terms supplied for the Structural Spectrography research lineage. Review provenance and ownership before adding third-party or upstream code.
