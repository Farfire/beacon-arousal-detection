"""Replay saved temporal networks and calibrate small fusion weights by night."""
import json
from pathlib import Path
import numpy as np
import torch

from temporal_queue import (
    CONFIG, VARIANTS, QueueNet, arguments, calibrate, frozen, inputs,
    labels, metrics, score_night, validate_scores,
)

WEIGHTS = (0., .1, .25, .5)


def probabilities(args,ys,name):
    params = json.loads((args.output/f"{name}.json").read_text())["params"]
    mode, stage, dilations, heads = VARIANTS[params["variant"]]
    out = {}
    inputs_by_night = None
    for fold in CONFIG["folds"]:
        k = fold["fold"]
        seq = fold["calibration"]+fold["validation"]
        paths = {r:args.output/f"{name}_fold{k}_night{r}.npz" for r in seq}
        if all(p.exists() for p in paths.values()):
            out[k] = {}
            for r,p in paths.items():
                with np.load(p) as data:
                    out[k][r] = data["score"].astype(np.float64)
            continue
        if inputs_by_night is None:
            inputs_by_night = inputs(args,ys,mode,stage)
        p = args.output/f"{name}_fold{k}.pt"
        model = torch.load(p,map_location="cpu",weights_only=False)
        mean,std = model["mean"],model["std"]
        net = QueueNet(len(mean),dilations,heads,params.get("dropout",0))
        net.load_state_dict(model["weights"])
        net.eval()
        out[k] = {}
        for r in seq:
            bank = np.clip((inputs_by_night[r]-mean)/std,-12,12).astype(np.float32)
            out[k][r] = score_night(net,bank).astype(np.float64)
    return out


def main():
    cli = arguments()
    cli.add_argument("names",nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ys = labels(args.data)
    base = frozen(args.contrast,ys)
    for name in args.names:
        neural = probabilities(args,ys,name)
        mixtures = {
            w:{k:{r:w*neural[k][r]+(1-w)*s for r,s in scores.items()} for k,scores in base.items()}
            for w in WEIGHTS
        }
        for w in (.1,.25):
            validate_scores(f"{name}_blend{round(w*100)}",mixtures[w],ys,args.output,
                            dict(candidate=name,weight=w,baseline="frozen contrast blend",offline=True))
        selected, ranks = {}, []
        for fold in CONFIG["folds"]:
            k = fold["fold"]
            cy = np.concatenate([ys[r] for r in fold["calibration"]])
            trials = []
            for w in WEIGHTS:
                score = np.concatenate([mixtures[w][k][r] for r in fold["calibration"]])
                cut = calibrate(cy,score)
                trials.append(dict(weight=w,threshold=cut,f1=metrics(cy,score>=cut)["f1"]))
            pick = max(trials,key=lambda item:item["f1"])["weight"]
            selected[k] = mixtures[pick][k]
            ranks.append(dict(fold=k,selected_weight=pick,trials=trials))
        validate_scores(f"{name}_calibrated_fusion",selected,ys,args.output,
                        dict(candidate=name,baseline="frozen contrast blend",offline=True,
                             selected_only_on_calibration=ranks))


if __name__=="__main__":
    main()
