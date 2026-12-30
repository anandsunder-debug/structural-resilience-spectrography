"""NumPy-based STFT time-frequency feature engine."""
import numpy as np

def _prepare(signal, missing):
    x=np.asarray(signal,dtype=float)
    if x.ndim!=1 or x.size<8: raise ValueError("signal must be 1-D with at least 8 samples")
    if missing not in {"raise","interpolate"}: raise ValueError("missing must be raise or interpolate")
    bad=~np.isfinite(x)
    if bad.any():
        if missing=="raise": raise ValueError("signal contains non-finite samples")
        good=np.flatnonzero(~bad)
        if good.size<2: raise ValueError("at least two finite samples required")
        x=np.interp(np.arange(x.size),good,x[good])
    return x

def compute_spectral_features(signal,sampling_rate_hz,*,window_size=256,hop_size=None,
                              detrend=True,missing="raise",epsilon=1e-12):
    """Compute aggregate and frame-level one-sided STFT features using a Hann window."""
    x=_prepare(signal,missing)
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz<=0: raise ValueError("sampling rate must be positive")
    if window_size<8 or window_size>x.size: raise ValueError("invalid window_size")
    hop=window_size//2 if hop_size is None else int(hop_size)
    if hop<1 or hop>window_size: raise ValueError("invalid hop_size")
    if detrend: x=x-np.mean(x)
    starts=np.arange(0,x.size-window_size+1,hop)
    frames=np.stack([x[i:i+window_size] for i in starts])
    win=np.hanning(window_size); fft=np.fft.rfft(frames*win[None,:],axis=1)
    power=(np.abs(fft)**2)/max(float(np.sum(win**2)),epsilon)
    freq=np.fft.rfftfreq(window_size,d=1/sampling_rate_hz); mean_power=np.mean(power,axis=0)
    total=float(np.sum(mean_power)); prob=mean_power/total if total>epsilon else np.zeros_like(mean_power)
    entropy=float(-np.sum(prob[prob>0]*np.log(prob[prob>0]))/np.log(max(prob.size,2))) if total>epsilon else 0.0
    idx=int(np.argmax(mean_power)) if total>epsilon else 0
    return {"sampling_rate_hz":float(sampling_rate_hz),"window_size":int(window_size),"hop_size":hop,
        "frame_count":int(len(starts)),"frequency_hz":freq,"mean_power":mean_power,
        "frame_power":np.sum(power,axis=1),"rms":float(np.sqrt(np.mean(x**2))),
        "peak_absolute":float(np.max(np.abs(x))),"dominant_frequency_hz":float(freq[idx]),
        "spectral_centroid_hz":float(np.sum(freq*prob)),"spectral_entropy":entropy,
        "spectral_flatness":float(np.exp(np.mean(np.log(mean_power+epsilon)))/(np.mean(mean_power)+epsilon)),
        "total_spectral_power":total,"metadata":{"transform":"numpy_rfft_stft","window":"hann",
        "detrend":bool(detrend),"missing_policy":missing,"frequency_resolution_hz":float(sampling_rate_hz/window_size)}}

def band_power(frequency_hz,power,low_hz,high_hz):
    f=np.asarray(frequency_hz,dtype=float); p=np.asarray(power,dtype=float)
    if f.ndim!=1 or p.shape!=f.shape or low_hz<0 or high_hz<=low_hz: raise ValueError("invalid band arguments")
    return float(np.sum(p[(f>=low_hz)&(f<=high_hz)]))
