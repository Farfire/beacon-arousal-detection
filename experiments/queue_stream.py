"""Replay arbitrary raw sample chunks through a strictly causal Beacon queue."""
from collections import deque
import json
import time

from temporal_queue import BANDS, CONFIG, QueueNet, arguments, inputs, labels, score_night

import numpy as np
from scipy.fft import rfft
import torch

FS = 250
WINDOW = np.hanning(FS).astype(np.float32)


class Stream:
    def __init__(self, net, mean, std):
        self.net, self.mean, self.std = net, mean, std
        self.state = net.state()
        with torch.inference_mode():
            for _ in range(net.depth):
                net.step(torch.zeros((1,len(mean)),dtype=torch.float32),self.state)
        self.buffer = np.empty((12,0),dtype=np.float32)
        self.history = deque(maxlen=33)
        self.total = np.zeros((12,6),dtype=np.float64)
        self.second = 0

    def feature(self,x):
        v = (x-x.mean(axis=-1,keepdims=True))*WINDOW
        psd = abs(rfft(v,workers=1))**2*(2/(FS*(WINDOW**2).sum()))
        powers = np.stack([psd[:,l:h].sum(axis=-1) for l,h in BANDS],axis=-1)
        db = 10*np.log10(np.maximum(powers,1e-12))
        relative = db-10*np.log10(np.maximum(powers.sum(axis=-1,keepdims=True),1e-12))
        if len(self.history)>=3:
            self.total += self.history[-3]
        if len(self.history)==33:
            self.total -= self.history[0]
        count = min(self.second-2,30)
        residual = db-self.total/count if count>0 else np.zeros_like(db)
        self.history.append(db)
        self.second += 1
        features = np.concatenate([db.ravel(),relative.ravel(),residual.ravel()]).astype(np.float32)
        return np.clip((features-self.mean)/self.std,-12,12).astype(np.float32)

    @torch.inference_mode()
    def push(self,x):
        assert x.ndim==2 and x.shape[0]==12
        buffered = np.concatenate((self.buffer,x.astype(np.float32,copy=False)), axis=1)
        n = buffered.shape[1]//FS
        self.buffer = buffered[:,n*FS:].copy()
        output = []
        for i in range(n):
            t0 = time.perf_counter()
            z = self.feature(buffered[:,i*FS:(i+1)*FS])
            t1 = time.perf_counter()
            p = self.net.step(torch.from_numpy(z[None]),self.state)[0,0].sigmoid().item()
            t2 = time.perf_counter()
            output.append((p,t1-t0,t2-t1))
        return output


def main():
    cli = arguments()
    cli.add_argument("--full",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ys = labels(args.data)
    x = inputs(args,ys,"spectral",False)
    result = []
    for f in CONFIG["folds"]:
        k = f["fold"]
        saved = torch.load(args.output/f"causal_fold{k}.pt",weights_only=False,map_location="cpu")
        mean,std = saved["mean"],saved["std"]
        net = QueueNet(len(mean),(1,2,4,8,16),False)
        net.load_state_dict(saved["weights"])
        net.eval()
        comparisons = []
        for r in (f["validation"] if args.full else f["validation"][:2]):
            signal = np.load(args.data/f"signal_{r}.npy",mmap_mode="r")
            streaming = Stream(net,mean,std)
            n = len(ys[r]) if args.full else 600
            source = signal[:,:n*FS]
            reference = np.clip((x[r][:n]-mean)/std,-12,12).astype(np.float32)
            expected = score_night(net,reference)
            actual = []
            start = 0
            rng = np.random.default_rng(140+k)
            while start<source.shape[1]:
                stop = min(start+int(rng.integers(1,630)),source.shape[1])
                actual.extend(streaming.push(source[:,start:stop]))
                start = stop
                assert len(actual)==start//FS
            probs,t_s,t_model = np.array(actual).T
            error = float(max(abs(probs-expected)))
            assert np.allclose(probs,expected,atol=4e-6,rtol=2e-5),(r,error)
            comparisons.append(dict(night=r,decisions=n,maximum_probability_error=error,
                median_spectrum_ms=float(1000*np.median(t_s)),median_model_ms=float(1000*np.median(t_model)),
                median_compute_ms=float(1000*np.median(t_s+t_model)),
                p95_compute_ms=float(1000*np.quantile(t_s+t_model,.95))))
            print(f"Verified raw replay night {r}, {n} decisions",flush=True)
        result.append(dict(fold=k,replays=comparisons))
    report = dict(seconds_per_decision=1,lookahead_seconds=0,channels=12,architecture="causal signal-only",
                  acquisition_wait_ms=1000,compute="FFT, rolling normalizer, queue, sigmoid",
                  no_stages=True,replays=result)
    (args.output/"raw_stream_benchmark.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
