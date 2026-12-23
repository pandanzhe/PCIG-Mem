"""No-weight regression checks for study orchestration and reporting."""
import csv
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from task import HERE
from challenge import analyze, validate, train_grid, grid_counts
from task import load
from run import revision


def call(*args):
    return subprocess.check_output([sys.executable,*map(str,args)],cwd=HERE,text=True).strip()


def review():
    validate()
    r = analyze()
    assert json.loads(json.dumps(r))==json.loads((HERE/"challenge.json").read_bytes())
    grid = json.loads((HERE/"grid.json").read_bytes())
    for s in ("val","test"):
        assert len(grid[s]["options"])==480 and len(grid[s]["days"])==10
        assert all(d["baseline_max"]<=1.04851 and d["rejected"]<243 for d in grid[s]["days"].values())
    assert len(revision())==64
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        for stage,core,fit,ev in [("compare",True,39,3),("compare",False,51,3),
                                  ("test",True,0,42),("test",False,0,54)]:
            cmd = ["run.py",stage,"mock","--seeds",17,27,37,"--root",root,"--plan"]
            got = call(*cmd,*(["--core"] if core else []))
            assert got==f"training {fit} evaluation only {ev}"
        for name in ("local","reroll","grid_safe","grid_raw"):
            p = root/"17"/("test_"+name)
            p.mkdir(parents=True)
            metrics = dict(**r["original"]["normal"],grid=r["original"]["grid"],
                           language=r["language"]["normal"],combined=r["language"]["grid"],
                           single=r["single"],training_budget={})
            (p/"metrics.json").write_text(json.dumps(metrics))
        call("report.py",root,"--test")
        compare = json.loads((root/"test_paired.json").read_bytes())
        assert len(compare)==32 and all(v["average"]==0 for v in compare.values())
        with (root/"test_summary.csv").open() as stream:
            assert len(list(csv.DictReader(stream)))==48
    rows = load("train")
    safe,raw = (train_grid(rows,m) for m in ("grid_safe","grid_raw"))
    assert all(dict(a,table=e["table"])==dict(b,table=e["table"])==e
               for e,a,b in zip(rows,safe,raw))
    print("train",grid_counts(rows,dict(filtered=safe,unfiltered=raw)))
    print("Paired tests, frozen inputs, arm counts and reporting passed")


if __name__=="__main__":
    review()
