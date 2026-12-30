"""Directed load-aware SRI engine with an explicit, documented model family."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class SRIResult:
    sri_load: float
    response: np.ndarray
    harm: np.ndarray
    interaction: np.ndarray
    operator: np.ndarray
    minimum_singular_value: float
    condition_number: float
    stable_numerically: bool
    metadata: dict

def _vector(name, value, n):
    arr=np.asarray(value,dtype=float)
    if arr.shape!=(n,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite vector of length {n}")
    return arr

def compute_directed_sri(adjacency, coupling, stress, external_load, baseline_load,
                         *, singular_tolerance=1e-10, condition_limit=1e10):
    """A[i,j] means caller i -> callee j. J=A*coupling*stress[None,:].
    K=I-J.T; solve K g=e; harm=clip(g,0,1)*baseline_load.
    Stress and load vectors must be normalized to [0,1]. No silent clipping.
    """
    a=np.asarray(adjacency,dtype=float); c=np.asarray(coupling,dtype=float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1]: raise ValueError("adjacency must be square")
    n=a.shape[0]
    if c.shape!=(n,n): raise ValueError("coupling shape must match adjacency")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(c)): raise ValueError("matrices must be finite")
    if np.any(a<0) or np.any(c<0): raise ValueError("matrices must be non-negative")
    if np.any((a!=0)&(c==0)): raise ValueError("active edges require positive coupling")
    s=_vector("stress",stress,n); e=_vector("external_load",external_load,n); b=_vector("baseline_load",baseline_load,n)
    if any(np.any((v<0)|(v>1)) for v in (s,e,b)): raise ValueError("stress and loads must be in [0,1]")
    if singular_tolerance<=0 or condition_limit<=1: raise ValueError("invalid numerical thresholds")
    j=a*c*s[np.newaxis,:]; k=np.eye(n)-j.T
    sv=np.linalg.svd(k,compute_uv=False); sigma=float(sv[-1]); cond=float(np.linalg.cond(k))
    stable=bool(sigma>singular_tolerance and np.isfinite(cond) and cond<condition_limit)
    if not stable: raise np.linalg.LinAlgError(f"unstable SRI operator: sigma_min={sigma:.3e}, cond={cond:.3e}")
    response=np.linalg.solve(k,e); harm=np.clip(response,0,1)*b
    return SRIResult(float(1-np.mean(harm)),response,harm,j,k,sigma,cond,stable,
        {"operator_family":"directed_load_aware","edge_convention":"caller_to_callee",
         "operator_definition":"J=A*coupling*stress[None,:]; K=I-J.T",
         "harm_definition":"clip(response,0,1)*baseline_load","inputs_clipped":False})
