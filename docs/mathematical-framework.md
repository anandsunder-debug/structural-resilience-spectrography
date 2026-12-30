# Mathematical framework and implemented engines

## 1. Directed load-aware SRI

The implemented function is `srs.sri.compute_directed_sri`. Its explicit convention is caller-to-callee: A[i,j] represents i -> j. The caller supplies a non-negative adjacency A, non-negative coupling matrix alpha, node stress vector c in [0,1], external forcing e in [0,1], and baseline load b in [0,1].

The current implementation defines:

\[
J=A\odot\alpha\odot(\mathbf{1}c^T),\qquad K=I-J^T,
\]
\[
Kg=e,\qquad h_i=\operatorname{clip}(g_i,0,1)b_i,
\qquad SRI_{load}=1-\frac{1}{n}\sum_i h_i.
\]

It reports the minimum singular value and condition number of K and rejects numerically singular/ill-conditioned operators. Inputs are not silently clipped. This is a declared computational model; coupling and stress semantics must be calibrated for each use case. Do not compare scores across different input conventions without normalization and protocol alignment.

## 2. Undirected graph modes

The separate `srs.graph_modes.compute_graph_modes` engine requires a finite, symmetric, non-negative adjacency with no self-loops. It computes L=D-W, its eigenpairs, connected-component count, algebraic connectivity, spectral gap, trace of L+, and the Kirchhoff index for connected graphs. These outputs rely on undirected graph assumptions and must not be conflated with directed SRI.

## 3. Time-frequency features

The `srs.spectral.compute_spectral_features` engine uses a Hann-windowed, one-sided NumPy STFT. It returns frame powers, mean spectrum, RMS, peak amplitude, dominant frequency, spectral centroid, normalized spectral entropy, spectral flatness, and total spectral power. The sampling rate, window, hop, detrending, and missing-data policy are explicit metadata.

Frequency resolution is fs/window_size. Windowing and finite record length limit frequency resolution; signals should be sampled above the Nyquist requirement and aliasing should be considered. Interpolation is optional and must be reported.

## 4. Integration hypothesis

Compare feature vectors and model families, not an assumed composite index:

\[
\mathcal{M}_{SRI},\quad \mathcal{M}_{spec},\quad \mathcal{M}_{combined}.
\]

Use identical train/test partitions and matched workloads. A future scalar fusion requires calibration, orientation, units, missingness, and external validation before adoption.

## 5. Stability and limitations

Check conditioning, singular values, graph connectivity, sampling aliasing, and sensitivity to operator choice. Spectral association is not evidence of causation. These engines are research implementations, not validated production metrics.
