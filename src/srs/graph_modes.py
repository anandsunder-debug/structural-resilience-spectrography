"""Symmetric undirected graph-Laplacian modal feature engine."""
import numpy as np

def compute_graph_modes(adjacency,*,tolerance=1e-10):
    """Compute Laplacian eigenmodes and connectivity/resistance summaries."""
    w=np.asarray(adjacency,dtype=float)
    if w.ndim!=2 or w.shape[0]!=w.shape[1] or w.shape[0]<2: raise ValueError("adjacency must be square, n>=2")
    if not np.all(np.isfinite(w)) or np.any(w<0): raise ValueError("adjacency must be finite and non-negative")
    if not np.allclose(w,w.T,atol=tolerance,rtol=0): raise ValueError("adjacency must be symmetric")
    if not np.allclose(np.diag(w),0,atol=tolerance): raise ValueError("self-loops unsupported")
    lap=np.diag(np.sum(w,axis=1))-w
    vals,vecs=np.linalg.eigh(lap); vals[np.abs(vals)<tolerance]=0
    positive=vals[vals>tolerance]; components=int(np.sum(vals<=tolerance))
    pinv=np.linalg.pinv(lap,rcond=tolerance); trace=float(np.trace(pinv)); n=w.shape[0]
    return {"laplacian":lap,"eigenvalues":vals,"eigenvectors":vecs,
        "component_count":components,"algebraic_connectivity":float(vals[1]) if components==1 else 0.0,
        "spectral_gap":float(positive[0]) if positive.size else 0.0,
        "laplacian_pseudoinverse_trace":trace,
        "kirchhoff_index":float(n*trace) if components==1 else float("nan"),
        "metadata":{"operator_family":"undirected_laplacian","laplacian":"L=D-W",
                    "symmetric":True,"connected":components==1,"tolerance":tolerance}}
