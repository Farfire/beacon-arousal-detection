"""Whole-night uncertainty and identical-sample seed checks."""
import json
import numpy as np
import pandas as pd
import torch

from queue_fusion import probabilities
from temporal_queue import CONFIG, arguments, frozen, labels, validate_scores


def paired_bootstrap(output, name, reference="frozen_contrast"):
    def counts(which):
        frame = pd.read_csv(output/f"{which}_predictions.csv")
        result = []
        for _,g in frame.groupby("record"):
            y,p = g.target.to_numpy(bool),g.prediction.to_numpy(bool)
            result.append([(y&p).sum(),p.sum(),y.sum()])
        return np.array(result)
    frozen_counts = counts(reference)
    other_counts = counts(name)
    assert np.array_equal(frozen_counts[:,2],other_counts[:,2])
    order = np.random.default_rng(42).integers(0,len(frozen_counts),size=(20000,len(frozen_counts)))
    def f1(tallies):
        t,p,y = tallies[order].sum(axis=1).T
        return 2*t/(p+y)
    delta = f1(other_counts)-f1(frozen_counts)
    return dict(resampled_nights=len(frozen_counts),repetitions=len(delta),seed=42,
        delta_f1_p025=float(np.quantile(delta,.025)),delta_f1_median=float(np.median(delta)),
        delta_f1_p975=float(np.quantile(delta,.975)),positive_fraction=float(np.mean(delta>0)))


def main():
    args = arguments().parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ys = labels(args.data)
    baseline = frozen(args.contrast,ys)
    names = ("offline_rich", "offline_rich_seed1000", "offline_rich_seed2000")
    models = {name:probabilities(args,ys,name) for name in names}
    hashes = [[f["sample_hash"] for f in json.loads((args.output/f"{n}.json").read_text())["params"]["fits"]]
              for n in names]
    assert hashes[0]==hashes[1]==hashes[2]
    models["offline_rich_three_seeds"] = {
        k:{r:np.mean([models[n][k][r] for n in names],axis=0) for r in nights}
        for k,nights in baseline.items()
    }
    completed = ["offline_rich_blend10","offline_rich_blend25"]
    for name, network in models.items():
        if name==names[0]:
            continue
        for weight in ((.1,.25) if name=="offline_rich_three_seeds" else (.1,)):
            combo = {k:{r:(1-weight)*s+weight*network[k][r] for r,s in nights.items()}
                     for k,nights in baseline.items()}
            result = name+f"_blend{int(100*weight)}"
            validate_scores(result,combo,ys,args.output,dict(neural_weight=weight,
                  fit_sample_hashes=hashes[0], network=name,
                  members=list(names) if name=="offline_rich_three_seeds" else [name], offline=True))
            completed.append(result)
    result = dict(baseline="frozen_contrast",same_fit_sample_all_seeds=True,
                  empirical_bootstrap={name:paired_bootstrap(args.output,name) for name in completed})
    (args.output/"repeatability.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
