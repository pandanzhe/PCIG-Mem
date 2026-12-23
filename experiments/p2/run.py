"""Staged server runs with separate seeds and explicit final-test switch."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from model_runtime import identify,directory,preflight
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
METHODS = ["continue","terminal","return","immediate","local","shuffle","independent","logical","reroll"]
CORE = ["continue","return","local","logical","reroll","grid_raw","grid_safe"]
HISTORY = ("history","lookup")
LITERATURE = ["mgpo","rloo","dpo","reroll"]
METHODS += ["grid_raw","grid_safe","mgpo","rloo","dpo"]
CORE += ["mgpo","rloo","dpo"]


def revision():
    files = ["policy.py","task.py","metrics.py","challenge.py","action_scoring.py","run.py",
             "challenge.json","manifest.json","train_grid.json","external.py","ready.py","ready.json",
             "wording.py","wording.json","model_runtime.py","data.lock.json"]
    return hashlib.sha256(b"".join((HERE/name).read_bytes() for name in files)).hexdigest()


def schedule_jobs(commands,devices,execute=subprocess.run):
    pending = list(commands)
    free = list(devices)
    running = {}
    unfinished = {cmd[cmd.index("--out")+1] for cmd in pending}
    with ThreadPoolExecutor(max_workers=len(free)) as pool:
        while pending or running:
            for cmd in pending.copy():
                if not free:
                    break
                if "--adapter" in cmd and str(Path(cmd[cmd.index("--adapter")+1]).parent) in unfinished:
                    continue
                device = free.pop(0)
                env = os.environ.copy()
                if device is not None:
                    env["CUDA_VISIBLE_DEVICES"]=device
                out=cmd[cmd.index("--out")+1]
                print("GPU",device,"starting",out,flush=True)
                running[pool.submit(execute,cmd,check=True,env=env)]=(device,out)
                pending.remove(cmd)
            if not running:
                raise RuntimeError("Unresolved job dependencies")
            done,_=wait(running,return_when=FIRST_COMPLETED)
            for task in done:
                device,out=running.pop(task)
                task.result()
                unfinished.remove(out)
                free.append(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["preflight","smoke","pilot","curve","compare","test"])
    parser.add_argument("model",type=Path)
    parser.add_argument("--seeds",type=int,nargs="+",default=[17])
    parser.add_argument("--batch",type=int,choices=[2,4,8],default=4)
    parser.add_argument("--root",type=Path,default=HERE/"runs")
    parser.add_argument("--wording",action="store_true",help="Run only paired 8-phrase and 136-phrase SFT")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--core",action="store_true",help="14 core arms")
    choice.add_argument("--literature",action="store_true",help="8-arm prior-work comparison")
    parser.add_argument("--plan",action="store_true",help="Only count pending commands")
    parser.add_argument("--gpus",help="Visible CUDA device IDs, e.g. 0,1")
    parser.add_argument("--low-vram",action="store_true")
    parser.add_argument("--max-tokens",type=int,default=768)
    a = parser.parse_args()
    if a.low_vram:
        a.batch = 2
    devices = a.gpus.split(",") if a.gpus else [None]
    if a.gpus and (not all(x.isdecimal() and str(int(x))==x for x in devices) or len(set(devices))!=len(devices)):
        parser.error("Use distinct GPU IDs, e.g. 0,1")
    if len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0:
        parser.error("Use distinct nonnegative seeds")
    if a.wording and (a.core or a.literature or a.stage=="curve"):
        parser.error("--wording is a standalone SFT comparison")
    from data_sync import validate
    validate(HERE)
    from ready import check
    check()
    model = a.model.resolve(strict=not a.plan)
    if not a.plan and not (model/"config.json").exists():
        parser.error("Model folder missing config.json")
    if a.stage=="preflight":
        preflight(model,a.max_tokens)
        return
    digest = identify(model)[1] if (model/"config.json").is_file() else "plan"
    a.root = a.root.resolve()/directory(model,digest)
    if not a.plan:
        print("Report directory:",a.root,flush=True)
        import torch
        if a.gpus and max(map(int,devices))>=torch.cuda.device_count():
            parser.error("GPU index unavailable")
        if a.gpus and os.environ.get("CUDA_VISIBLE_DEVICES"):
            visible=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
            devices=[visible[int(i)] for i in devices]
    commands = []
    for seed in a.seeds:
        root = a.root.resolve()/str(seed)
        if a.stage=="smoke":
            root = root/"smoke"
        names = ["base","sft"]
        if a.stage=="curve":
            names = ["sft10","sft30","sft"]
        if a.stage in ("compare","test","smoke"):
            names.extend(HISTORY)
            names += LITERATURE if a.literature else CORE if a.core else METHODS
        if a.wording:
            names = ["sft_original","sft"]
        for name in names:
            test = a.stage=="test"
            mode = "eval" if test or name=="base" else "sft" if name.startswith("sft") else name
            days = int(name[3:]) if name in ("sft10","sft30") else 70
            out = root/(("test_" if test else "")+name)
            if out.exists():
                if not (out/"metrics.json").is_file():
                    parser.error(f"Incomplete run {out}. Archive it or change --root.")
                cfg = json.loads((out/"config.json").read_bytes())
                if (cfg.get("model_sha256")!=digest or cfg.get("low_vram")!=a.low_vram or
                        cfg.get("max_tokens")!=a.max_tokens or cfg.get("revision")!=revision() or cfg["model"]!=str(model) or cfg["batch"]!=a.batch or
                        cfg["manifest"]!=json.loads((HERE/"manifest.json").read_bytes())):
                    parser.error("Changed data/model/batch. Use fresh --root")
                continue
            cmd = [sys.executable,str(HERE/"policy.py"),mode,"--model",str(model),
                   "--out",str(out),"--seed",str(seed),"--batch",str(a.batch),"--days",str(days)]
            cmd.extend(["--max-tokens",str(a.max_tokens)])
            if a.low_vram:
                cmd.append("--low-vram")
            if test and name in HISTORY:
                cmd.extend(["--context",name])
            if name=="sft_original":
                cmd.append("--original")
            if name in METHODS or (test and name in ("sft","sft_original",*HISTORY)):
                adapter = root/(name if test else "sft")/"adapter"
                if test and not a.plan:
                    if not (adapter/"adapter_config.json").exists() or not (adapter.parent/"metrics.json").exists():
                        parser.error(f"Missing or incomplete {adapter}")
                    src = json.loads((adapter.parent/"config.json").read_bytes())
                    if (src.get("model_sha256")!=digest or src.get("revision")!=revision() or src["model"]!=str(model) or src["smoke"]
                            or src["original"]!=(name=="sft_original")):
                        parser.error("Incompatible checkpoint")
                cmd.extend(["--adapter",str(adapter)])
            if test:
                cmd.append("--test")
            if a.stage=="smoke":
                cmd.append("--smoke")
            commands.append(cmd)
    if a.plan:
        print("training",sum(c[2]!="eval" for c in commands),"evaluation only",sum(c[2]=="eval" for c in commands))
        return
    schedule_jobs(commands,devices)


if __name__=="__main__":
    main()
