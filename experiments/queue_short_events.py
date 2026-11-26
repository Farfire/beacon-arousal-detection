"""Calibration-only short-event protection for the offline score blend."""
import json
import numpy as np
import torch

from queue_fusion import probabilities
from temporal_queue import CONFIG, arguments, calibrate, frozen, intervals, labels, validate_scores

BASE = "offline_rich"
NETWORKS = (BASE,BASE+"_seed1000",BASE+"_seed2000")


def short_regions(base,threshold):
    result = np.zeros(len(base),dtype=bool)
    for l,r in intervals(base>=.6*threshold):
        if r-l<=8:
            result[max(0,l-1):min(len(base),r+1)] = True
    return result


def count_above(scores, y, grid):
    order = np.argsort(scores)
    below = np.searchsorted(scores[order],grid,side="left")
    tp_prefix = np.r_[0,np.cumsum(y[order])]
    return tp_prefix[-1]-tp_prefix[below],len(scores)-below


def thresholds(y, base, baseline_cut, score, short):
    grid = np.unique(np.quantile(score,np.linspace(0,1,201)))
    st,tp_st = count_above(score[short],y[short],grid)
    other,tp_other = count_above(score[~short],y[~short],grid)
    positives = st[:,None]+other[None,:]
    preds = tp_st[:,None]+tp_other[None,:]
    f1 = 2*positives/(preds+y.sum())
    missed = np.zeros(f1.shape,dtype=np.int32)
    parent_missed = 0
    for l,r in intervals(y):
        if r-l>5:
            continue
        parent_missed += int(np.max(base[l:r])<baseline_cut)
        mask = short[l:r]
        s = score[l:r]
        missed += (grid[:,None]>np.max(s[mask],initial=-np.inf)) & (
                   grid[None,:]>np.max(s[~mask],initial=-np.inf))
    eligible = missed<=parent_missed
    assert eligible.any()
    best = f1[eligible].max()
    rows,cols = np.where(eligible & (f1==best))
    j = np.argmin((preds-positives)[rows,cols])
    a,b = rows[j],cols[j]
    return dict(near=float(grid[a]),other=float(grid[b]),short_misses=int(missed[a,b]),
                parent_short_misses=parent_missed,calibration_f1=float(best),quantiles=len(grid))


def main():
    args = arguments().parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ys = labels(args.data)
    baseline = frozen(args.contrast,ys)
    models = [probabilities(args,ys,n) for n in NETWORKS]
    scores, picked = {}, []
    for fold in CONFIG["folds"]:
        k = fold["fold"]
        r = fold["calibration"][0]
        score = {j:.75*x+.25*np.mean([m[k][j] for m in models],axis=0) for j,x in baseline[k].items()}
        t = calibrate(ys[r],baseline[k][r])
        masks = {j:short_regions(x,t) for j,x in baseline[k].items()}
        pick = thresholds(ys[r],baseline[k][r],t,score[r],masks[r])
        picked.append(dict(fold=k,base_cutoff=t,**pick))
        scores[k] = {j:x-np.where(masks[j],pick["near"],pick["other"]) for j,x in score.items()}
        actual = int(sum((scores[k][r][l:h]<0).all() for l,h in intervals(ys[r]) if h-l<=5))
        assert actual==pick["short_misses"]
    validate_scores("offline_rich_short_guard",scores,ys,args.output,dict(
        thresholds=picked,short_region="<=8 seconds at 0.6*base threshold and ±1 second",
        offline=True,score="margin against the designated region threshold",
        policy="calibration missed short events at most frozen parent",neural_weight=.25),fixed_cutoff=0.)


if __name__=="__main__":
    main()
