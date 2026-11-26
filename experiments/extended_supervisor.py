"""Checkpoint the requested finite research session without a scheduled automation."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import signal
from subprocess import Popen, check_output
from time import sleep


@dataclass(frozen=True)
class Job:
    name: str
    process: str
    flags: tuple
    resource: str
    out: tuple
    requires: tuple = ()


def planned(p):
    out=[]
    rotations=json.loads((p/"configs/cv_extended_rotations.json").read_text())["protocols"]
    for name in rotations:
        path=Path("rotations")/name
        all_names=("hgb","catboost","queue0","queue1000","queue2000","unet")
        dep=tuple(path/f"{m}_fold{i}.json" for i in range(5) for m in all_names)
        for k in range(5):
            for resource,remains in (("cpu",all_names[:-1]),("gpu",all_names[-1:])):
                out.append(Job(f"rotate_{name}_{k}_{resource}","extended_rotations.py",
                    ("--protocol",name,"--fold",str(k),resource),resource,
                    tuple(path/f"{m}_fold{k}.json" for m in remains)))
        out.append(Job(f"rotate_{name}_report","extended_rotations.py",
                       ("--protocol",name,"aggregate"),"cpu",(path/"summary.json",),dep))
    deps=tuple(Path("final")/f"selection_fold{i}.json" for i in range(3))
    out.extend([
       Job("nested_report","extended_replay.py",("grid",),"cpu",(Path("nested_summary.json"),),deps),
       Job("nested_decoding","extended_decoding.py",("--nested-only",),"cpu",
           (Path("decoders_nested_family.json"),),(Path("nested_summary.json"),))
    ])
    # The manifest takes finished-file requirements and remains extensible during this session.
    return out


def snapshot(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser()
    for key in ("data","psd","contrast","out","queue","channel","python"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--deadline",required=True)
    args=p.parse_args()
    deadline=datetime.fromisoformat(args.deadline)
    assert deadline.utcoffset() is not None
    work=Path(__file__).resolve().parents[1]
    root=args.out.resolve()
    root.mkdir(exist_ok=True,parents=True)
    jobs=planned(work)
    by_name={j.name:j for j in jobs}
    logdir=root/"supervisor_logs"
    logdir.mkdir(exist_ok=True)
    status=root/"supervisor_status.json"
    running={}
    attempts={}
    results={}
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,stop)

    def exists(items):
        return all((root/x).is_file() for x in items)

    def launch(j):
        env=os.environ.copy()
        env["PYTHONPATH"]=os.pathsep.join(map(str,[work/"src",work/"experiments",
             work.parent/"temporal-queue/experiments",work.parent/"channel-montage/experiments",
             root/"python"]))
        args_for=[str(args.python.absolute()),"-u",str(work/"experiments"/j.process),
                  "--data",str(args.data.resolve()),"--contrast",str(args.contrast.resolve()),
                  "--out",str(root)]
        if j.process!="extended_rotations.py":
            args_for.extend(("--psd",str(args.psd.resolve()),"--queue",str(args.queue.resolve()),
                             "--channel",str(args.channel.resolve())))
        args_for.extend(j.flags)
        log_path=logdir/f"{j.name}.log"
        with log_path.open("ab") as log:
            child=Popen(args_for,stdout=log,stderr=log,cwd=work,env=env,start_new_session=True)
        attempts[j.name]=attempts.get(j.name,0)+1
        running[j.name]=child
        print("start",j.name,child.pid,flush=True)

    while True:
        now=datetime.now(deadline.tzinfo)
        if stopped or now>=deadline:
            for name,child in running.items():
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    results[name]="stopped_at_requested_deadline" if not stopped else "interrupted"
            final=True
        else:
            final=False
        for name,child in list(running.items()):
            rc=child.poll()
            if rc is not None:
                running.pop(name)
                results[name]="complete" if rc==0 and exists(by_name[name].out) else f"exit_{rc}"
                print("finish",name,results[name],flush=True)
        for j in jobs:
            if exists(j.out) and j.name not in running:
                results[j.name]="complete"
        if not final and now<deadline-timedelta(minutes=10):
            concurrent=check_output(["ps","-axo","command="],text=True).splitlines()
            external_cpu=sum((" -u experiments/extended_grid.py " in x or
                              " -u experiments/extended_reweight.py " in x)
                             and "Python -u" in x for x in concurrent)
            external_gpu=any(" -u experiments/extended_spectrogram.py " in x and "Python -u" in x
                             for x in concurrent)
            capacity={"cpu":max(0,3-external_cpu),"gpu":0 if external_gpu else 1}
            for name in running:
                capacity[by_name[name].resource]-=1
            for j in jobs:
                if results.get(j.name)!="complete" and j.name not in running and attempts.get(j.name,0)<2:
                    if capacity[j.resource]>0 and exists(j.requires):
                        launch(j)
                        capacity[j.resource]-=1
        snapshot(status,dict(updated=now.isoformat(),deadline=deadline.isoformat(),complete=final,
                planned=len(jobs),running={k:v.pid for k,v in running.items()},results=results,attempts=attempts))
        if final:
            return
        sleep(20)


if __name__=="__main__":
    main()
