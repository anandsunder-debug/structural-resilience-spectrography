# Mathematical framework (working note)

## Structural resilience
For a directed load-aware graph, define a declared interaction matrix and capacity model before constructing an operator such as \(K=I-J^T\). A response may be obtained from \(Kg=e\), subject to invertibility and conditioning checks. Any bounded harm and resilience mapping must state its normalization and clipping rules.

A separate undirected formulation may use a symmetric adjacency \(W\), degree matrix \(D\), and Laplacian \(L=D-W\). Quantities involving \(L^+\) rely on the corresponding graph and connectivity assumptions. This formulation is not interchangeable with the directed load-aware model.

## Spectrography
For an observed feature signal \(x(t)\), time-frequency transforms (e.g. STFT) produce a representation \(X(\tau, f)\). Modal features may be derived from explicitly declared operators and boundary conditions. Record window, overlap, detrending, normalization, frequency resolution, and missing-data treatment.

## Integration hypothesis
Compare feature vectors, not an assumed composite index:
\[
\mathcal{M}_{SRI},\quad \mathcal{M}_{spec},\quad \mathcal{M}_{combined}.
\]
Use identical train/test partitions and matched workloads. Any future scalar fusion requires calibration, orientation, units, missingness, and external validation before adoption.

## Stability and limitations
Check conditioning, singular values, graph connectivity, sampling aliasing, and sensitivity to operator choice. A spectral association is not evidence of causation.
