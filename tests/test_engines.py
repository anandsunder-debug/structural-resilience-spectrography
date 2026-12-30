import numpy as np
import pytest
from srs.sri import compute_directed_sri
from srs.spectral import compute_spectral_features, band_power
from srs.graph_modes import compute_graph_modes

def test_directed_sri_identity():
    out=compute_directed_sri(np.zeros((2,2)),np.zeros((2,2)),[0,0],[.2,.4],[.5,.5])
    assert out.sri_load==pytest.approx(.85)
    assert out.minimum_singular_value==pytest.approx(1)

def test_directed_sri_propagation():
    a=np.array([[0,1],[0,0.]])
    c=np.array([[0,.5],[0,0.]])
    out=compute_directed_sri(a,c,[0,.5],[.2,.2],[1,1])
    assert out.response[1]>.2
    assert 0<=out.sri_load<=1

def test_sri_rejects_ill_conditioned():
    a=np.array([[0,1],[1,0.]])
    c=np.ones((2,2))*.999999999
    with pytest.raises(np.linalg.LinAlgError):
        compute_directed_sri(a,c,[1,1],[.1,.1],[1,1],condition_limit=1e5)

def test_spectral_finds_sine():
    fs=128; t=np.arange(1024)/fs; x=np.sin(2*np.pi*8*t)
    out=compute_spectral_features(x,fs,window_size=256,hop_size=128)
    assert out["dominant_frequency_hz"]==pytest.approx(8)
    assert 0<=out["spectral_entropy"]<=1

def test_spectral_missing_policy():
    x=np.sin(np.arange(128)); x[10]=np.nan
    with pytest.raises(ValueError): compute_spectral_features(x,32,window_size=32)
    assert np.isfinite(compute_spectral_features(x,32,window_size=32,missing="interpolate")["rms"])

def test_band_power_and_graph_modes():
    fs=64; t=np.arange(256)/fs; x=np.sin(2*np.pi*4*t)
    spec=compute_spectral_features(x,fs,window_size=64)
    assert band_power(spec["frequency_hz"],spec["mean_power"],3,5)>0
    graph=compute_graph_modes([[0,1,0],[1,0,1],[0,1,0]])
    assert graph["component_count"]==1 and graph["algebraic_connectivity"]>0
