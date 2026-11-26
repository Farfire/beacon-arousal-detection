"""Generate local cross-channel features from the original 250 Hz recordings."""
import argparse
from pathlib import Path

from channel_montage import past, robust, labels

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d

PAIRS = ((0,1),(6,7),(0,3),(1,7),(8,9),(0,10),(1,10),(8,10),(10,11))
VIRTUAL = ((0,3),(1,7),(3,6),(0,6),(8,9))
BANDS = ((1,4),(4,8),(8,12),(12,16),(16,25),(25,35))
FS=250
WINDOW=np.hanning(FS).astype(np.float32)


def summarize_parts(x):
    values = robust(x)
    return np.column_stack([values, values-past(values,30)]).astype(np.float32)


def band_power(psd):
    return np.stack([psd[...,lo:hi].sum(axis=-1) for lo,hi in BANDS],axis=-1)


def envelopes(z):
    psd=np.abs(z)**2
    powers=10*np.log10(np.maximum(band_power(psd),1e-9))
    l,r=np.array(PAIRS).T
    return powers[:,l,:],powers[:,r,:]


def envelope_features(a,b):
    a,b=robust(a),robust(b)
    return np.column_stack([a*b,np.minimum(a,b),abs(a-b)])


def raw_products(x):
    l,r=np.array(PAIRS).T
    product=x[:,l]*x[:,r]
    mean=product.mean(axis=-1)
    energy=np.sqrt((x[:,l]**2).mean(axis=-1)*(x[:,r]**2).mean(axis=-1))
    return np.column_stack([np.sign(mean)*np.log1p(abs(mean)),
                            np.log1p(abs(product).mean(axis=-1)),
                            np.log1p(product.std(axis=-1)),mean/np.maximum(energy,1e-9)])


def coherent_power(cross,pa,pb):
    averaged=uniform_filter1d(cross.real,3,axis=0,mode="nearest") + 1j*uniform_filter1d(
        cross.imag,3,axis=0,mode="nearest")
    a,b=[uniform_filter1d(p,3,axis=0,mode="nearest") for p in (pa,pb)]
    # Coherence at each frequency bin, then average within band.
    coh=np.minimum(1,abs(averaged)**2/np.maximum(a*b,1e-12))
    return np.stack([coh[...,lo:hi].mean(axis=-1) for lo,hi in BANDS],axis=-1)


def mixes(x):
    l,r=np.array(VIRTUAL).T
    signals=np.column_stack(((x[:,l]+x[:,r])*.5,(x[:,l]-x[:,r])*.5))
    psd=np.abs(rfft(signals*WINDOW,workers=2))**2
    return np.column_stack([np.log1p(signals.std(axis=-1)),
                  np.log1p(np.abs(np.diff(signals,axis=-1)).mean(axis=-1)),
                  np.log10(np.maximum(band_power(psd),1e-9)).reshape(len(x),-1)])


def self_check():
    t=np.arange(FS)/FS
    x=np.tile(np.sin(2*np.pi*19*t).astype(np.float32),(8,12,1))
    y=raw_products(x)
    assert np.allclose(y[:,-len(PAIRS):],1)
    z=rfft(x*WINDOW,workers=1)
    zz=z[:,0:1,:36]
    p=abs(zz)**2
    coherence=coherent_power(zz*zz.conj(),p,p)
    assert np.allclose(coherence[...,4],1,atol=.02)
    assert np.isfinite(mixes(x)).all()


def feature_sets(signal):
    n=signal.shape[-1]//FS
    chunks = {k:[] for k in ("envelope_a","envelope_b","waveform_products","spatial_mixes",
                            "cross","pa","pb")}
    l,r=np.array(PAIRS).T
    for start in range(0,n,512):
        raw=signal[:,start*FS:min(start+512,n)*FS].reshape(12,-1,FS).transpose(1,0,2)
        x=raw-raw.mean(axis=-1,keepdims=True)
        z=rfft(x*WINDOW,workers=2)[...,:36]
        a,b=envelopes(z)
        chunks["envelope_a"].append(a.reshape(len(x),-1))
        chunks["envelope_b"].append(b.reshape(len(x),-1))
        chunks["waveform_products"].append(raw_products(x))
        chunks["spatial_mixes"].append(mixes(x))
        chunks["cross"].append(z[:,l]*z[:,r].conj())
        chunks["pa"].append(abs(z[:,l])**2)
        chunks["pb"].append(abs(z[:,r])**2)
    h={k:np.concatenate(v) for k,v in chunks.items()}
    coh=coherent_power(h["cross"],h["pa"],h["pb"]).reshape(n,-1)
    clean={"coherence":coh,"waveform_products":h["waveform_products"],
           "spatial_mixes":h["spatial_mixes"],"envelope_products":envelope_features(
           h["envelope_a"],h["envelope_b"])}
    return {k:summarize_parts(v) for k,v in clean.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    self_check()
    ys=labels(args.data)
    for r,y in ys.items():
        sig=np.load(args.data/f"signal_{r}.npy",mmap_mode="r")
        assert sig.shape==(12,len(y)*FS)
        for k,x in feature_sets(sig).items():
            assert len(x)==len(y) and np.isfinite(x).all()
            np.save(args.output/f"input_{k}_{r}.npy",x)
        print("Interactions done",r,flush=True)


if __name__=="__main__":
    main()
