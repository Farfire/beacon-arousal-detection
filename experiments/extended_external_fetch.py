"""Fetch a fixed, licensed PhysioNet subset, selected without reading labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from subprocess import run

import numpy as np

BASE="https://physionet.org/files/challenge-2018/1.0.0/training"
RECORD=re.compile(r"tr[0-9]{2}-[0-9]{4}")


def fetch(base,r):
    dest=base/r
    dest.mkdir(parents=True,exist_ok=True)
    out={}
    for ext in ("hea","arousal","mat"):
        path=dest/f"{r}.{ext}"
        url=f"{BASE}/{r}/{r}.{ext}"
        if not path.exists():
            tmp=path.with_suffix(".partial")
            run(["curl","--fail","--silent","--show-error","--location","--retry","3",
                 "--max-time","240",url,"-o",str(tmp)],check=True)
            tmp.replace(path)
        digest=hashlib.file_digest(open(path,"rb"),"sha256").hexdigest() if hasattr(
            hashlib,"file_digest") else None
        if digest is None:
            h=hashlib.sha256()
            with path.open("rb") as f:
                for data in iter(lambda:f.read(1024*1024),b""):
                    h.update(data)
            digest=h.hexdigest()
        out[ext]=dict(bytes=path.stat().st_size,sha256=digest,url=url)
    print("Downloaded",r,round(out["mat"]["bytes"]/1e6,1),"MB",flush=True)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--external",type=Path,required=True)
    args=p.parse_args()
    source=args.external/"meta/RECORDS"
    rows=source.read_text().splitlines()
    names=sorted({Path(r).name for r in rows if RECORD.fullmatch(Path(r).name)})
    assert len(names)==994
    picked=sorted(np.random.default_rng(20261126).choice(names,12,replace=False).tolist())
    manifest=args.external/"manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_text())["records"]==picked
        return
    (args.external/"chosen_records.json").write_text(json.dumps(picked,indent=2)+"\n")
    with ThreadPoolExecutor(max_workers=2) as pool:
        cards=dict(zip(picked,pool.map(lambda r:fetch(args.external,r),picked),strict=True))
    manifest.write_text(json.dumps(dict(source=BASE,license="ODC-BY-1.0",records=picked,files=cards),
                                   indent=2)+"\n")


if __name__=="__main__":
    main()
